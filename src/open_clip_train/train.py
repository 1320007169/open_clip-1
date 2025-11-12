import json
import logging
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel.distributed import DistributedDataParallel

try:
    import wandb
except ImportError:
    wandb = None

from open_clip import get_input_dtype, CLIP, CustomTextCLIP
from open_clip_train.distributed import is_master
from open_clip_train.zero_shot import zero_shot_eval
from open_clip_train.precision import get_autocast


def aggregate_features(feature_tensors: list, aggregation_type='mean'):
    aggregated = []
    for tensor in feature_tensors:
        if tensor.ndim < 1 or tensor.shape[0] == 0: continue # 确保至少有一个 patch
        if aggregation_type == 'mean':
            aggregated.append(torch.mean(tensor.float(), dim=0)) # 确保是 float 类型
        elif aggregation_type == 'max':
            aggregated.append(torch.max(tensor.float(), dim=0)[0])
        else:
            raise ValueError(f"Unsupported aggregation type: {aggregation_type}")
    
    if not aggregated: return None
    return torch.stack(aggregated, dim=0)

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def postprocess_clip_output(model_out):
    return {
        "image_features": model_out[0],
        "text_features": model_out[1],
        "logit_scale": model_out[2]
    }


def unwrap_model(model):
    if hasattr(model, 'module'):
        return model.module
    else:
        return model


def backward(total_loss, scaler):
    if scaler is not None:
        scaler.scale(total_loss).backward()
    else:
        total_loss.backward()


def train_one_epoch(model, data, loss, epoch, optimizer, scaler, scheduler, dist_model, args, tb_writer=None):
    device = torch.device(args.device)
    autocast = get_autocast(args.precision, device_type=device.type)
    input_dtype = get_input_dtype(args.precision)

    model.train()
    if args.distill:
        dist_model.eval()

    data['train'].set_epoch(epoch)  # set epoch in process safe manner via sampler or shared_epoch
    dataloader = data['train'].dataloader
    num_batches_per_epoch = dataloader.num_batches // args.accum_freq
    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

    if args.accum_freq > 1:
        accum_images, accum_texts, accum_features = [], [], {}

    losses_m = {}
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()

    data_iter = iter(dataloader)
    for i in range(len(dataloader)): # 1. 使用索引迭代更安全
        # ... (梯度清零, 步数计算等不变) ...
        step = num_batches_per_epoch * epoch + i // args.accum_freq
        i_accum = i // args.accum_freq

        # 2. 安全地获取批次数据
        try:
            batch = next(data_iter)
        except StopIteration:
            logging.warning("DataLoader iterator finished unexpectedly.")
            break
        # 3. 检查批次是否有效 (由 collate_fn 返回 None)
        if batch is None or batch[0] is None or batch[1] is None:
             logging.warning(f"Skipping empty or invalid batch at step {step}.")
             continue
        images, texts = batch

        
        if args.dataset_type == "wsi_features":
            # images 是一个列表
            aggregated_images = aggregate_features(images, aggregation_type='mean') # 调用聚合
            # 5. 检查聚合结果是否有效
            if aggregated_images is None:
                logging.warning(f"Skipping batch at step {step} due to aggregation failure.")
                continue
            # 6. 将聚合后的特征放到目标设备
            images = aggregated_images.to(device=device, non_blocking=True)
        else:
            images = images.to(device=device, dtype=input_dtype, non_blocking=True)
        texts = texts.to(device=device, non_blocking=True)

        data_time_m.update(time.time() - end)
        optimizer.zero_grad()

        if args.accum_freq == 1:
            with autocast():
                model_out = model(images, texts)
                logit_scale = model_out["logit_scale"]
                if args.distill:
                    with torch.no_grad():
                        dist_model_out = dist_model(images, texts)
                    model_out.update({f'dist_{k}': v for k, v in dist_model_out.items()})
                losses = loss(**model_out, output_dict=True)

                total_loss = sum(losses.values())
                losses["loss"] = total_loss

            backward(total_loss, scaler)
        else:
            # First, cache the features without any gradient tracking.
            with torch.no_grad():
                with autocast():
                    model_out = model(images, texts)

                    for f in ("logit_scale", "logit_bias"):
                        model_out.pop(f, None)

                    for key, val in model_out.items():
                        if key in accum_features:
                            accum_features[key].append(val)
                        else:
                            accum_features[key] = [val]

                accum_images.append(images)
                accum_texts.append(texts)

            # If (i + 1) % accum_freq is not zero, move on to the next batch.
            if ((i + 1) % args.accum_freq) > 0:
                # FIXME this makes data time logging unreliable when accumulating
                continue

            # Now, ready to take gradients for the last accum_freq batches.
            # Re-do the forward pass for those batches, and use the cached features from the other batches as negatives.
            # Call backwards each time, but only step optimizer at the end.
            optimizer.zero_grad()
            for j in range(args.accum_freq):
                images = accum_images[j]
                texts = accum_texts[j]
                with autocast():
                    model_out = model(images, texts)

                    inputs_no_accum = {}
                    inputs_no_accum["logit_scale"] = logit_scale = model_out.pop("logit_scale")
                    if "logit_bias" in model_out:
                        inputs_no_accum["logit_bias"] = model_out.pop("logit_bias")

                    inputs = {}
                    for key, val in accum_features.items():
                        accumulated = accum_features[key]
                        inputs[key] = torch.cat(accumulated[:j] + [model_out[key]] + accumulated[j + 1:])

                    losses = loss(**inputs, **inputs_no_accum, output_dict=True)
                    del inputs
                    del inputs_no_accum
                    total_loss = sum(losses.values())
                    losses["loss"] = total_loss

                backward(total_loss, scaler)

        if scaler is not None:
            if args.horovod:
                optimizer.synchronize()
                scaler.unscale_(optimizer)
                if args.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                with optimizer.skip_synchronize():
                    scaler.step(optimizer)
            else:
                if args.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            optimizer.step()

        # reset gradient accum, if enabled
        if args.accum_freq > 1:
            accum_images, accum_texts, accum_features = [], [], {}

        # Note: we clamp to 4.6052 = ln(100), as in the original paper.
        with torch.no_grad():
            unwrap_model(model).logit_scale.clamp_(0, math.log(100))

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i_accum + 1
        if is_master(args) and (i_accum % args.log_every_n_steps == 0 or batch_count == num_batches_per_epoch):
            batch_size = len(images)
            num_samples = batch_count * batch_size * args.accum_freq * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch

            # NOTE loss is coarsely sampled, just master node and per log update
            for key, val in losses.items():
                if key not in losses_m:
                    losses_m[key] = AverageMeter()
                losses_m[key].update(val.item(), batch_size)

            logit_scale_scalar = logit_scale.item()
            loss_log = " ".join(
                [
                    f"{loss_name.capitalize()}: {loss_m.val:#.5g} ({loss_m.avg:#.5g})" 
                    for loss_name, loss_m in losses_m.items()
                ]
            )
            samples_per_second = args.accum_freq * args.batch_size * args.world_size / batch_time_m.val
            samples_per_second_per_gpu = args.accum_freq * args.batch_size / batch_time_m.val
            logging.info(
                f"Train Epoch: {epoch} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f}, {samples_per_second:#g}/s, {samples_per_second_per_gpu:#g}/s/gpu "
                f"LR: {optimizer.param_groups[0]['lr']:5f} "
                f"Logit Scale: {logit_scale_scalar:.3f} " + loss_log
            )

            # Save train loss / etc. Using non avg meter values as loggers have their own smoothing
            log_data = {
                "data_time": data_time_m.val,
                "batch_time": batch_time_m.val,
                "samples_per_second": samples_per_second,
                "samples_per_second_per_gpu": samples_per_second_per_gpu,
                "scale": logit_scale_scalar,
                "lr": optimizer.param_groups[0]["lr"]
            }            
            log_data.update({name:val.val for name,val in losses_m.items()})

            log_data = {"train/" + name: val for name, val in log_data.items()}

            if tb_writer is not None:
                for name, val in log_data.items():
                    tb_writer.add_scalar(name, val, step)
            
            if args.wandb:
                assert wandb is not None, 'Please install wandb.'
                log_data['step'] = step  # for backwards compatibility
                wandb.log(log_data, step=step)
            
            # resetting batch / data time meters per log window
            batch_time_m.reset()
            data_time_m.reset()
        # end for


def evaluate(model, data, epoch, args, tb_writer=None, tokenizer=None):
    metrics = {}
    if not is_master(args):
        return metrics
    device = torch.device(args.device)
    model.eval()

    zero_shot_metrics = zero_shot_eval(model, data, epoch, args, tokenizer=tokenizer)
    metrics.update(zero_shot_metrics)

    autocast = get_autocast(args.precision, device_type=device.type)
    input_dtype = get_input_dtype(args.precision)

    if 'val' in data and (args.val_frequency and ((epoch % args.val_frequency) == 0 or epoch == args.epochs)):
        dataloader = data['val'].dataloader
        num_samples = 0
        samples_per_val = dataloader.num_samples

        # FIXME this does not scale past small eval datasets
        # all_image_features @ all_text_features will blow up memory and compute very quickly
        
        all_image_features, all_text_features = [], []
        # --- 新增：存储原始信息 ---
        all_image_origins = [] # 存储图像路径/文件夹
        all_text_origins = []  # 存储原始文本标题
        is_wsi_dataset = hasattr(dataloader.dataset, 'feature_dirs')#?
        is_agg_wsi_dataset = (dataloader is not None) and hasattr(dataloader.dataset, 'feature_files')
        cumulative_loss = 0.0
        cumulative_gen_loss = 0.0
        all_image_features, all_text_features = [], []
        with torch.inference_mode():
            for i, batch in enumerate(dataloader):
                if batch is None or batch[0] is None or batch[1] is None:
                    logging.warning(f"Evaluation: Skipping empty/invalid batch {i}.")
                    continue
                images, texts = batch

               

                if args.dataset_type == "wsi_features":
                    # images 是一个列表
                    aggregated_images = aggregate_features(images, aggregation_type='mean') # 使用与训练相同的聚合
                    if aggregated_images is None:
                        logging.warning(f"Evaluation: Skipping batch {i} due to aggregation failure.")
                        continue
                    images = aggregated_images.to(device=device, dtype=input_dtype, non_blocking=True)
                else:
                    # 原始逻辑
                    images = images.to(device=device, dtype=input_dtype, non_blocking=True)
                    print("images shape:", images.shape)

                texts = texts.to(device=device, non_blocking=True)
 #start
                batch_size = texts.shape[0] # collate_fn 过滤后的实际 batch size
                start_idx = num_samples # 使用 num_samples 作为当前 batch 的起始索引
                end_idx = start_idx + batch_size

                try:
                    if is_wsi_dataset:
                        all_image_origins.extend(dataloader.dataset.feature_dirs[start_idx:end_idx])
                        all_text_origins.extend(dataloader.dataset.captions[start_idx:end_idx])
                    elif is_agg_wsi_dataset:
                        all_image_origins.extend(dataloader.dataset.feature_files[start_idx:end_idx])
                        all_text_origins.extend(dataloader.dataset.captions[start_idx:end_idx])
                    else: # 假设是标准 CsvDataset
                        all_image_origins.extend(dataloader.dataset.images[start_idx:end_idx])
                        all_text_origins.extend(dataloader.dataset.captions[start_idx:end_idx])
                except Exception as e:
                     logging.error(f"Error retrieving origins for batch {i} (indices {start_idx}-{end_idx}): {e}")
                     # 补齐占位符以防止崩溃
                     all_image_origins.extend(["<error_retrieving_origin>"] * batch_size)
                     all_text_origins.extend(["<error_retrieving_text>"] * batch_size)
                #end

                with autocast():
                    model_out = model(images, texts)
                    image_features = model_out["image_features"]
                    text_features = model_out["text_features"]
                    logit_scale = model_out["logit_scale"]
                    # features are accumulated in CPU tensors, otherwise GPU memory exhausted quickly
                    # however, system RAM is easily exceeded and compute time becomes problematic
                    all_image_features.append(image_features.cpu())
                    all_text_features.append(text_features.cpu())
                    logit_scale = logit_scale.mean()
                    logits_per_image = logit_scale * image_features @ text_features.t()
                    logits_per_text = logits_per_image.t()

                    batch_size = images.shape[0]
                    labels = torch.arange(batch_size, device=device).long()
                    total_loss = (
                        F.cross_entropy(logits_per_image, labels) +
                        F.cross_entropy(logits_per_text, labels)
                    ) / 2

                    gen_loss = maybe_compute_generative_loss(model_out)

                cumulative_loss += total_loss * batch_size
                num_samples += batch_size
                if is_master(args) and (i % 100) == 0:
                    logging.info(
                        f"Eval Epoch: {epoch} [{num_samples} / {samples_per_val}]\t"
                        f"Clip Loss: {cumulative_loss / num_samples:.6f}\t")

                    if gen_loss is not None:
                        cumulative_gen_loss += gen_loss * batch_size
                        logging.info(
                            f"Generative Loss: {cumulative_gen_loss / num_samples:.6f}\t")
            if not all_image_features or not all_text_features:
                 logging.error("Evaluation failed: No valid batches processed in validation set.")
                 return metrics
            val_metrics, img2text_preds, text2img_preds = get_clip_metrics(
                image_features=torch.cat(all_image_features),
                text_features=torch.cat(all_text_features),
                logit_scale=logit_scale.cpu(),
            )
            loss = cumulative_loss / num_samples
            metrics.update(
                {**val_metrics, "clip_val_loss": loss.item(), "epoch": epoch, "num_samples": num_samples}
            )
#start
            mismatched_samples = []
            num_val_samples = len(all_image_origins)
            
 # 全量特征张量（CPU），用于后续相似度读取
            all_image_tensor = torch.cat(all_image_features)  # shape (N, D), CPU
            all_text_tensor = torch.cat(all_text_features)   # shape (N, D), CPU
            num_feature_samples = all_image_tensor.shape[0]
            
            # 修正：比较总 orig 数量与总特征数量（使用全量特征）
            if num_val_samples != num_feature_samples:
                logging.error(f"Mismatch between origin count ({num_val_samples}) and feature count ({num_feature_samples}). Skipping mismatch logging.")
            else:
                # 计算全量相似度矩阵（在 CPU 上计算，避免占用 GPU）
                try:
                    logit_scale_val = float(logit_scale.cpu().item()) if isinstance(logit_scale, torch.Tensor) else float(logit_scale)
                except Exception:
                    # 兜底：如果 logit_scale 不可用，设置为 1.0 并记录警告
                    logit_scale_val = 1.0
                    logging.warning("logit_scale unavailable; using 1.0 for similarity computations.")
                
                with torch.no_grad():
                    # similarity_matrix shape: (N_images, N_texts)
                    similarity_matrix = logit_scale_val * (all_image_tensor @ all_text_tensor.t())

#start
                    text_norm = F.normalize(all_text_tensor.float(), dim=-1)   # (N, D)
                    text_to_text_sim = text_norm @ text_norm.t()               # (N, N)

                    top5_vals, top5_idx = torch.topk(similarity_matrix, k=5, dim=1)  # (N,5), (N,5)

                    content_sim_threshold = getattr(args, "content_sim_threshold", 0.999)
                    detailed_mismatches = []  # 新增：记录“top-1 错误且内容不匹配”的样本（含 top-5 详情）
                    #end new 
                
                print("--- 开始错误匹配分析 ---")
                for idx in range(num_val_samples):
                    # img -> text
                    try:
                        pred_text_idx = int(img2text_preds[idx].item())
                    except Exception as e:
                        logging.error(f"Failed to read img2text_preds[{idx}]: {e}")
                        continue

                    if pred_text_idx < 0 or pred_text_idx >= num_feature_samples:
                        logging.error(f"pred_text_idx {pred_text_idx} out of bounds (0..{num_feature_samples-1}) for image index {idx}. Skipping this sample.")
                    else:
                        if idx != pred_text_idx:
                            mismatched_samples.append({
                                "type": "img2text_mismatch",
                                "image_index": idx,
                                "image_origin": all_image_origins[idx],
                                "true_text": all_text_origins[idx],
                                "predicted_text_index": pred_text_idx,
                                "predicted_text": all_text_origins[pred_text_idx],
                                "similarity": float(similarity_matrix[idx, pred_text_idx].item())
                            })
                    
                    # text -> img
                    try:
                        pred_img_idx = int(text2img_preds[idx].item())
                    except Exception as e:
                        logging.error(f"Failed to read text2img_preds[{idx}]: {e}")
                        continue

                    if pred_img_idx < 0 or pred_img_idx >= num_feature_samples:
                        logging.error(f"pred_img_idx {pred_img_idx} out of bounds (0..{num_feature_samples-1}) for text index {idx}. Skipping this sample.")
                    else:
                        if idx != pred_img_idx:
                            # 文本->图像相似度对应 similarity_matrix[pred_img_idx, idx]
                            mismatched_samples.append({
                                "type": "text2img_mismatch",
                                "text_index": idx,
                                "true_text": all_text_origins[idx],
                                "true_image_origin": all_image_origins[idx],
                                "predicted_image_index": pred_img_idx,
                                "predicted_image_origin": all_image_origins[pred_img_idx],
                                "similarity": float(similarity_matrix[pred_img_idx, idx].item())
                            })
                    
                        # ========== 新增：只记录“top-1 错误 且 内容不匹配”的样本，附 top-5 ==========
                    # top-1 预测（来自 top5_idx）
                    top1_idx = int(top5_idx[idx, 0].item())
                    if top1_idx != idx:
                        # 文本-文本相似度（真实文本 vs top1 预测）
                        content_sim = float(text_to_text_sim[idx, top1_idx].item())
                        if content_sim < content_sim_threshold:  # 只记录“内容不匹配”的错误
                            cur_top5 = []
                            for j in range(5):
                                cand_idx = int(top5_idx[idx, j].item())
                                cur_top5.append({
                                    "index": cand_idx,
                                    "text": all_text_origins[cand_idx],
                                    "img_txt_logit": float(top5_vals[idx, j].item()),
                                    "txt_txt_sim": float(text_to_text_sim[idx, cand_idx].item()),
                                })
                            detailed_mismatches.append({
                                "type": "img2text_mismatch_content_mismatch",
                                "image_index": idx,
                                "image_origin": all_image_origins[idx],
                                "true_text_index": idx,
                                "true_text": all_text_origins[idx],
                                "top1_index": top1_idx,
                                "top1_text": all_text_origins[top1_idx],
                                "top1_txt_txt_sim": content_sim,
                                "top5": cur_top5,
                            })


                # 保存到文件
                print("--- 保存文件 ---")
                mismatch_file_path = os.path.join(args.checkpoint_path, f"epoch_{epoch}_mismatches.jsonl")
                try:
                    with open(mismatch_file_path, "w", encoding='utf-8') as f:
                        for sample in mismatched_samples:
                            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        for sample in detailed_mismatches:
                            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    logging.info(
                        f"--- 找到 {len(mismatched_samples)} 个 top1 错误，"
                        f"{len(detailed_mismatches)} 个'内容不匹配'的 top1 错误（含 top5 详情）。保存: {mismatch_file_path} ---"
                    )
                except Exception as e:
                    logging.error(f"保存错误样本文件失败: {e}")
            
            if gen_loss is not None:
                gen_loss = cumulative_gen_loss / num_samples
                metrics.update({"val_generative_loss": gen_loss.item()})


    if not metrics:
        return metrics

    logging.info(
        f"Eval Epoch: {epoch} "
        + "\t".join([f"{k}: {round(v, 4):.4f}" for k, v in metrics.items()])
    )

    log_data = {"val/" + name: val for name, val in metrics.items()}

    if args.save_logs:
        if tb_writer is not None:
            for name, val in log_data.items():
                tb_writer.add_scalar(name, val, epoch)

        with open(os.path.join(args.checkpoint_path, "results.jsonl"), "a+") as f:
            f.write(json.dumps(metrics))
            f.write("\n")

    if args.wandb:
        assert wandb is not None, 'Please install wandb.'
        if 'train' in data:
            dataloader = data['train'].dataloader
            num_batches_per_epoch = dataloader.num_batches // args.accum_freq
            step = num_batches_per_epoch * epoch
        else:
            step = None
        log_data['epoch'] = epoch
        wandb.log(log_data, step=step)

    return metrics

#修改了这个函数
def get_clip_metrics(
        image_features, 
        text_features, 
        logit_scale,
        content_sim_threshold: float = 0.99999,  # 匹配“相同内容”的阈值 (非常接近 1.0)
        semantic_sim_threshold: float = 0.98  # 匹配“相似语义”的阈值
):
    """
    计算所有指标 (R@K, mean/median rank, ContentMatch, SemanticMatch)
    【只使用特征向量】
    并返回 logits 和 top-1 预测索引
    """
    metrics = {}
    
    # --- 1. 预计算 文本-文本 相似度矩阵 (用于 Idea 1 和 2) ---
    # (使用 .float() 确保精度，并在 CPU 上计算)
    text_features_norm = F.normalize(text_features.float().cpu(), dim=-1)
    # text_to_text_sim[i, j] = 文本 i 和 文本 j 的相似度
    text_to_text_sim = text_features_norm @ text_features_norm.t()
    # ---

    # 计算 图-文 相似度
    # (确保所有操作都在 CPU 上，因为 .detach().cpu() 已被调用)
    logits_per_image = (logit_scale.cpu() * image_features.cpu().float() @ text_features_norm.t()).detach()
    logits_per_text = logits_per_image.t().detach()

    logits = {"image_to_text": logits_per_image, "text_to_image": logits_per_text}
    ground_truth = torch.arange(len(text_features)).view(-1, 1)
    
    num_samples = len(text_features)
    
    img2text_preds = None
    text2img_preds = None

    for name, logit in logits.items():
        # ranking 是 (N, N) 的矩阵，每一行是按相似度排序的索引
        ranking = torch.argsort(logit, descending=True)
        
        # --- 1. 计算 Top-1 预测索引 (用于错误分析) ---
        top_1_preds = ranking[:, 0]
        if name == "image_to_text":
            img2text_preds = top_1_preds
        elif name == "text_to_image":
            text2img_preds = top_1_preds
        
        # --- 2. 计算你原来的指标 (索引匹配) ---
        # preds 是 (N,) 的张量，存储了真实匹配项 (ground_truth) 在 ranking 中的排名
        preds = torch.where(ranking == ground_truth)[1]
        preds = preds.detach().cpu().numpy()
        
        metrics[f"{name}_mean_rank"] = preds.mean() + 1
        metrics[f"{name}_median_rank"] = np.floor(np.median(preds)) + 1
        for k in [1, 5, 10]:
            # 重命名为你原始的 R@k，保持一致性
            metrics[f"{name}_R@{k}"] = np.mean(preds < k) 

        # --- 3. 新增：计算 "内容匹配" R@K (Idea 1) ---
        for k in [1, 5, 10]:
            top_k_preds_indices = ranking[:, :k] # (N, k)
            hits = 0
            for i in range(num_samples):
                # 检查 真实文本i 与 预测的top-k文本 之间的【文本相似度】
                predicted_sims = text_to_text_sim[i, top_k_preds_indices[i]]
                if torch.any(predicted_sims > content_sim_threshold): # 使用高阈值
                    hits += 1
            metrics[f"{name}_R@{k}_ContentMatch(>{int(content_sim_threshold*100)}%)"] = hits / num_samples

        # --- 4. 新增：计算 "语义匹配" R@K (Idea 2) ---
        for k in [1, 5, 10]:
            top_k_preds_indices = ranking[:, :k] # (N, k)
            hits = 0
            for i in range(num_samples):
                # 检查 真实文本i 与 预测的top-k文本 之间的【文本相似度】
                predicted_sims = text_to_text_sim[i, top_k_preds_indices[i]]
                if torch.any(predicted_sims > semantic_sim_threshold): # 使用语义阈值
                    hits += 1
            metrics[f"{name}_R@{k}_SemanticMatch(>{int(semantic_sim_threshold*100)}%)"] = hits / num_samples

    # --- 返回所有需要的值 (与你提供的函数签名一致) ---
    return metrics, img2text_preds, text2img_preds

def maybe_compute_generative_loss(model_out):
    if "logits" in model_out and "labels" in model_out:
        token_logits = model_out["logits"]
        token_labels = model_out["labels"]
        return F.cross_entropy(token_logits.permute(0, 2, 1), token_labels)

# Time-Aware Retrieval (TAR)

The model identifier in the code, release paths and checkpoint is `T5`.

## Report release, 16 December 2026

The [report cohort](../../datasets/photo_random_v2/) contains 198,338 real training photos, 28,346 validation photos and 56,674 test photos. We fine-tuned the last two visual blocks of OpenAI CLIP ViT-L/14 and kept epoch 4 (validation median 6.71 km). T0 retrieves 50 visually similar training photos. T1 scores the position of each reference at the query date. We selected the date penalty γ = 1 and the location weight λ = 0.25 on validation.

```text
score = visual similarity − γ × min(|query year − reference year| / 50, 1)
        + λ × T1 similarity between the query and the reference position
```

We take the midpoint of each date interval and skip the penalty if either date is missing. The highest-scoring reference supplies the predicted location. The [test results](../../results/photo_random_v2/t5_reranker/) give a mean LV95 error of **14.47 km**, a median of **1.10 km** and **48,006 / 56,674 (84.71%)** below 25 km.

### Run the trained model

From a clone of this repository, install Git LFS and the project's TAR Python dependencies (see [requirements](../../requirements-lock.txt)). Then run these commands at the repository root. Replace the example path and year with your own.

```sh
git lfs pull --include="models/t5_reranker/release/run/**"
python models/t5_reranker/release/predict_image.py --image /path/to/photo.jpg --year 1871
```

The command runs on CPU and outputs the predicted latitude and longitude, the selected training photo ID and its visual rank. The release contains the fine-tuned CLIP vision encoder, the T5 checkpoint and the reference index for 198,338 training photos. The index stores photo IDs, projected image features, years and coordinates. See the [SHA-256 checksums](release/SHA256SUMS).

For a precomputed raw 768-dimensional CLIP feature from the release encoder, the feature-based entry point also accepts an interval or an unknown date.

```sh
python -m models.t5_reranker.predict_photo \
  --model models/t5_reranker/release/run/t5/T5/T5.pt \
  --gallery models/t5_reranker/release/run/t5/T5/t5_gallery.npz \
  --feature /path/to/query.npy --date-min 1930 --date-max 1940
```

### Refit and score TAR

The original refit used the frozen assignment below and a separate availability mask. Follow the [v2 data instructions](../../datasets/photo_random_v2/) to supply the local JPEG paths in `AVAILABILITY`. Set `META` to the SMAPshot parquet file, `NEW` to an empty private output directory, `GEO` to the directory containing the Swiss boundaries and grid, and `BASE` to the public `openai/clip-vit-large-patch14` snapshot `32bd64288804d66eefd0ccbe215aa642df71cc41`. The filtered v2 list is for direct joins and auditing. The refit scripts check the original split file's digest.

```sh
SPLIT=datasets/photo_random_v1/main.csv.gz
python -m scripts.photo_random.train_clip --split-csv "$SPLIT" --availability "$AVAILABILITY" \
  --metadata "$META" --cantons "$GEO/ne_admin1_ch.gpkg" --grid-source "$GEO/grid_1km.npy" \
  --base-snapshot "$BASE" --data-root "$NEW/dataset" --run-dir "$NEW/clip" \
  --device cuda --batch-size 16 --microbatch-size 8 --fp16 --epochs 5
python -m scripts.photo_random.train_t5 --split-csv "$SPLIT" --data-root "$NEW/dataset" \
  --encoder-checkpoint "$NEW/clip/encoder/model.safetensors" --output-dir "$NEW/t5" --device cuda
python -m scripts.photo_random.report_metrics --predictions "$NEW/t5/T5/test_predictions.parquet" \
  --availability "$AVAILABILITY" --metadata "$META" --output "$NEW/t5/report_metrics.json"
```

The [11 December scores](../../results/photo_random_v1/t5_reranker/) are retained separately. The corresponding [original model files](https://github.com/mia-san-king/Project_2_AI4Science/tree/953e9f0461a58adba3ab36af4038a16dabdc0ddc/models/t5_reranker/release) remain in Git history.

## Archived Gao spatial-split release

原地理划分的 T5 输入来自 Gao 微调的 CLIP ViT-L/14（v2B）。真实照片和扩增照片都用同一版冻结的视觉编码器提取特征，再用这些特征训练 T0 和 T1。官方 T5 的重排系数为 γ = 1、λ = 0.5。下面的单图命令使用预先计算的匹配图库。

```sh
python -m models.t5_reranker.predict_photo \
  --model /path/to/official/experts/T5.pt --gallery /path/to/official/experts/t5_gallery.npz \
  --feature photo.npy --date-min 1930 --date-max 1940
```

同一组官方测试上的 64,009 张照片中，7,014 张实际定位误差在 5 km 以内，中位误差为 36.24 km。

## Original spatial-split fitting and evaluation

在仓库根目录运行以下三个入口。尖括号表示应替换的路径。`<图库>` 包含 `features/`、`meta/` 及实际使用的训练划分，`<T3目录>` 包含本次 T3 的 `summary.json` 和 `predictions.parquet`。两份编码器权重须来自同一训练条件。输出选择新的目录。

```text
python -m models.t5_reranker.candidates --t3-dir <T3目录> --data-root <图库> --split-csv <图库划分> --checkpoint <T3使用的T0.pt> --output-dir <候选目录>
python -m models.t5_reranker.rerank --candidates <候选目录> --data-root <图库> --split-csv <图库划分> --t0 <T3使用的T0.pt> --t1 <T1.pt> --output <T5结果目录> --device cuda
python -m models.t5_reranker.evaluate --t5 <T5结果目录>/predictions.parquet --t3 <T3目录>/predictions.parquet --t1 <T1网格预测.parquet> --data-root <原始真实数据目录> --split-csv <原始真实划分> --candidates <候选目录> --output <T5结果目录>/comparison.json
```

第一步重建已记录的 CPU T3 候选，核对纯视觉与按年份重排的赢家。第二步在验证集选定权重后才计算测试集预测。输出包括模型 `T5.pt`、所有候选权重的验证结果 `validation.json`、逐图预测 `predictions.parquet` 和含输入输出指纹的 `run.json`。第三步按同一张真实查询照片配对比较 T3 和 T5，并以 T1 的独立网格预测作参照。

## 给一张新照片定位

输入项目使用的 768 维原始 CLIP ViT-L/14 图片向量，保存为形状为 `(768,)` 或 `(1,768)` 的 `.npy` 文件。有日期时提供两个端点，未知时省略。模型文件打包了 T0、T1 权重以及 γ 和 λ。推理需要拟合时使用的图库缓存和划分，单张查询无需真实坐标或任何预先计算的候选。

```text
python -m models.t5_reranker.predict_photo --model <T5结果目录>/T5.pt --data-root <图库> --split-csv <图库划分> --feature <查询特征.npy> --date-min 1910 --date-max 1920 --device cuda
```

输出含获选照片的 `neighbor_id`、`lat_pred`、`lon_pred`、视觉名次和各项得分。与 T3 一样，预测只能取自真实训练照片的坐标。

## 8,192 张扩散图的本地实验

使用 176,308 张真实训练照片及其 8,192 张变体。T3 的 γ 为 1，T5 用全部 29,529 张验证照片从 14 个预设 λ 中选中 1。下表按同一张查询照片配对统计。误差为大圆距离中位数，命中线为 25 km。

| 划分 | T3 → T5 中位误差 | T3 → T5 命中率 | 净增命中 |
| --- | ---: | ---: | ---: |
| 验证集 | 25.36 → 22.13 km | 49.69% → 53.04% | +987 |
| 常规测试 | 29.43 → 26.70 km | 45.38% → 48.22% | +1,349 |
| 伯尔尼留出 | 93.60 → 93.49 km | 5.48% → 6.96% | +50 |
| 提契诺留出 | 84.28 → 85.59 km | 3.12% → 2.97% | −20 |

对常规测试集的 93 个地理块做 1,000 次配对重采样，25 km 命中率增幅的 95% 区间为 2.01–3.64 个百分点。该区间衡量地理块的抽样差异，此次实验只使用一组已训练好的编码器。本机检查点与逐图结果保存在仓库工作区的 `data/local_runs/t5_aug8192/results/`。

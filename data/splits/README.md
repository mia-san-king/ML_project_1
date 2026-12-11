# 按原片随机划分（v1）

[照片名单](photo_random_v1/main.csv.gz) 是新一轮训练、调参和评估共用的划分。[校验摘要](photo_random_v1/summary.json) 给出了输入和输出的 SHA-256，以及旧区域在新集合中的分布。[原地理划分](main.csv.gz) 对应此前发表在本仓库的实验数字。

原数据有 355,281 张真实照片。我们保留地面及斜视照片，范围涵盖瑞士及国界外 5 km。原伯尔尼市留出区、提契诺州留出区和 13,515 张旧缓冲带照片全部参加随机分配。相同地点可以有不同原片。随机种子为 0，先按原片组 ID 排序，再用 NumPy PCG64 打乱，按组分配 70%/10%/20%。

| 集合 | 原片组 | 真实照片 | 现有特征覆盖的真实照片 |
| --- | ---: | ---: | ---: |
| 训练 `train` | 198,346 | 198,523 | 188,794 |
| 验证 `val` | 28,335 | 28,371 | 26,952 |
| 测试 `test_in` | 56,671 | 56,718 | 54,100 |

**读取名单。** `id` 连接照片元数据。`source_group` 指同一原片及检测出的副本，整组只占一个有效集合。`parent_id` 是对应的真实照片 ID，真实照片本身的 `parent_id` 等于其 `id`。`block` 和 `previous_split` 只用于事后分析。测试时所有模型使用相同的真实照片 ID；旧评估脚本里写死的伯尔尼、提契诺测试入口只适用于旧实验。

**变体。** 基础训练和参考图库取 `split == "train" and is_synthetic == 0`。使用扩增时，另有 5,657 张已知扩散变体可用于训练；按 `parent_id` 映射回真实参考照片。其余 2,535 张标为 `unused_variant`，从训练、图库、验证和测试中排除。验证和测试均只含真实照片。

**去重和缓存。** 原片组由馆方原始编号（连同所属机构）、规范化档案图片 URL、变体的父图关系，以及已有 Gao 特征中完全相同或余弦相似度至少为 0.999 的照片对共同确定。在所有有效集合间，已识别出的原片组交集为空。不同裁剪、未关联的档案条目仍可能漏检。`has_cached_feature` 标记冻结划分时的特征覆盖。13,766 张缺特征的真实照片已获分配，其中包括全部旧缓冲带；这些照片只做了档案身份核对。补特征后应复核新增的视觉近重复，再将其计入模型对比。

**训练新模型。** Gao 的 CLIP 在旧地理划分上微调，用旧验证集选 checkpoint。新测试集有 35,402 张原属旧训练集，另有 5,933 张原属旧验证集。对这次基准，需微调 CLIP 的模型从原始预训练权重开始；更新参数只用新训练原片及其合格变体。新实验按新训练名单建图库、微调并拟合模型，在新验证集上选参数。这里用旧特征识别副本和核对读取流程。用当前已有特征覆盖范围比较时，测试分母是 54,100 张；全量测试分母是 56,718 张。报告成绩时注明实际使用的那一组。

**复现。** 从仓库根目录运行下列命令。将 `DATASET` 指向与摘要中校验值匹配的非公开元数据和 8,192 张变体的合并特征缓存。输出选新目录。

```sh
DATASET=data/photo_random_v1_inputs
python -m scripts.make_photo_random_split \
  --metadata "$DATASET/meta/smapshot.parquet" \
  --canonical-split data/splits/main.csv.gz \
  --feature-ids "$DATASET/features/clip_vitl14_ids.npy" \
  --features "$DATASET/features/clip_vitl14.npy" \
  --output-dir /tmp/photo-random-v1-rebuilt
```

**用新划分重新训练 CLIP 和 T5。** 在仓库根目录执行下面的命令。令 `RUN` 指向本轮私有输出目录，`META` 指向带档案信息的元数据，`IMAGES` 指向原图目录，`GEO` 指向含瑞士州界和网格的目录。`BASE` 是原版 OpenAI CLIP ViT-L/14 快照 `32bd64288804d66eefd0ccbe215aa642df71cc41` 的本地目录。

```sh
SPLIT=data/splits/photo_random_v1/main.csv.gz
python -m scripts.photo_random.prepare_images \
  --split-csv "$SPLIT" --metadata "$META" --images-root "$IMAGES" \
  --output-dir "$RUN/raw"
python -m scripts.photo_random.train_clip \
  --split-csv "$SPLIT" --availability "$RUN/raw/availability.csv.gz" \
  --metadata "$META" --cantons "$GEO/ne_admin1_ch.gpkg" --grid-source "$GEO/grid_1km.npy" \
  --base-snapshot "$BASE" --data-root "$RUN/dataset" --run-dir "$RUN/clip" \
  --device cuda --batch-size 16 --microbatch-size 8 --fp16 --epochs 5
python -m scripts.photo_random.train_t5 \
  --split-csv "$SPLIT" --data-root "$RUN/dataset" \
  --encoder-checkpoint "$RUN/clip/encoder/model.safetensors" --output-dir "$RUN/t5" --device cuda
```

每次运行先冻结可用原图清单。12 月 11 日的首轮对照取划分时已有特征、且共享盘有原图的真实照片。旧特征只标识哪些原图已经核对过。CLIP 从这些原图重新学习最后两个视觉 Transformer 层，再按验证集 LV95 中位误差选择一轮，为三个集合重新提取 768 维特征。补回的原图保存在独立目录，供复核后用于后续实验。

T5 在本轮的真实训练照片上学习两座塔并建立参考图库。它先检索视觉上最相似的 50 张参考图，再结合年份和位置匹配分数选出一个坐标。两项重排权重在验证集上选择。`T5/summary.json` 汇总实际覆盖数和测试集平均、中位平面误差；`T5/test_predictions.parquet` 保存逐张测试照片的结果。

**提交结果。** 按[报告的 Evaluations 小节](../../report/sections/data_benchmark.tex)，所有模型在同一批真实测试照片上报告三项指标：实际定位误差的均值、中位数（km），以及实际误差严格小于 25 km 的照片百分比。对能估计单张照片误差的模型，另按模型预计误差升序，分别取前 1% 和 5%，报告入选照片的实际平均和中位误差。分数相同时按照片 ID 升序。T5 单独提交时报告全体测试指标。首轮使用同一份已冻结的原图清单，共 54,100 张测试照片。

用下面的入口从逐图预测生成提交指标。将 `AVAILABILITY` 指向本轮冻结的原图清单，将 `PREDICTIONS` 指向只含测试照片的 Parquet 文件，其中应有 `id`、`lat_pred` 和 `lon_pred`。有预计误差的模型再传入 `--estimated-error-column` 和对应的列名。评分器从档案元数据读取真实坐标，按瑞士 LV95 平面距离评分。

```sh
python -m scripts.photo_random.report_metrics \
  --predictions "$PREDICTIONS" --availability "$AVAILABILITY" \
  --metadata "$META" --output "$RUN/report_metrics.json"
```

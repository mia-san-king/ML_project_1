历史照片定位

archive_localization.py 对应历史档案辅助定位。geo_prior_matching.py 对应地理先验融合匹配。
reproduction/ 保存原始研究 notebook，用于重跑原实验及其对照。它们沿用原来的
DHLab scratch 路径、样本划分、特征缓存和环境。两个 Python 入口接受本地的 CSV
和 NPZ，可以用小样本独立运行。x、y 和所有网格坐标均为 EPSG:2056（米）。
示例命令从本目录运行，CSV 及 NPZ 路径可替换成绝对路径。
Python 3.10 或更新版本。安装依赖可运行 python -m pip install -r requirements.txt。
边框实验另需原项目的 GeoCLIP 环境与模型。


1. 历史档案辅助定位

同站聚合
  python archive_localization.py pool metadata.csv station_arrays.npz pooled.csv
  python archive_localization.py pool metadata.csv retrieval_arrays.npz pooled_score.csv --kind score

  metadata.csv 列为 id,split,collection_id,view_type,title,date_shot_min,date_shot_max。
  复用 v39 的馆藏 12、地面视角、站名加日期以及每组至少两张照片的筛选。
  NPZ 包含 ids [N]、scores [N,C]、candidate_xy [C,2]。每行分数对应同一组候选，
  其含义可以是 v7 坐标概率，也可以是候选参考照的视觉或融合分数。概率模式输出单图、
  同站概率均值、同站对数概率均值、同样组大小的随机分组。分数模式聚合原始分数。
  v44 使用地区级候选时的每格最大分数和跨视角聚合，保留在原 notebook 中。

序号插值
  python archive_localization.py interpolate train_anchors.csv query_catalog.csv catalog_predictions.csv
  python archive_localization.py interpolate train_anchors.csv query_catalog.csv catalog_strict.csv --frozen-rules

  锚点 CSV 列为 id,collection_id,original_id,x,y，使用训练图库中已知位置的照片。
  查询 CSV 列为 id,collection_id,original_id。使用 --frozen-rules 或 --rules 时
  还需提供 view_type。输出前后锚点插值、最近锚点、随机坐标对照、两侧序号最大差、
  锚点距离和四锚点轨迹偏差。输出只包含找到合法锚点且符合所选规则的查询，
  计算覆盖率时分母使用完整查询 CSV。重跑阈值校准及同距离错误锚点对照使用 v31 notebook。

边框干预
  python archive_localization.py frame frame_queries.csv geo_grid.csv frame_results.csv --mask training_frame_mask.png --hub-model VicenteVivanco/geoclip-geolocation

  查询 CSV 列为 path,split,station，可额外带 x,y 以计算 5 km／25 km 命中率。
  geo_grid.csv 列为 latitude,longitude,x,y。原实验的瑞士 5 km 网格和配对抽样
  见 v50 notebook。可用 --train train_images.csv（path 列）从训练照片重建掩膜，
  或直接载入随附的训练集掩膜。可用 --revision 指定原 v16 记录的模型版本，
  --hub-model 也接受兼容 GeoCLIP 的本地模型目录。输出每站、每种干预的预测峰值、
  相对原图的位移与可计算的定位命中率。


2. 地理先验融合匹配

准备本地输入
  原项目下 v10_results/ 提供 v7_gallery.npz 和 v7_reference.pt。
  checkpoint_backups/v6_snapshot_20261122_192321_ee0f04/v6_assets/feature_caches/
  v2B_6dc10602ae1e0189ecc4/ 提供 ids.npy 和 features.npy。下面用 CACHE 指代这一级目录。
  v8_results/tuned_cosine_matched_train_loo_predictions.csv.gz 提供训练图库的 ID 及
  true_x,true_y。选取其 id,true_x,true_y 列并把坐标改名为 x,y，即可用作参考照 CSV。
  查询 IDs 可来自 v10_results/*_predictions.csv.gz 中的逐图 CSV，例如
  adaptive_selected_test_in_predictions.csv.gz。输入必须与图库互斥。

  python geo_prior_matching.py pack query_ids.csv CACHE queries.npz
  python geo_prior_matching.py pack references.csv CACHE references.npz --reference
  python geo_prior_matching.py targets references.csv v7_gallery.npz targets.npz

  pack 按 ID 对齐原 v2 视觉特征。若自行构造 NPZ，查询包含 ids [N], features [N,D]，
  参考照包含 ids [R], features [R,D], xy [R,2]。targets 生成最近 8 格点的索引与
  归一化高斯权重（标准差 3 km）。完整训练使用 v7 notebook。

排名
  python geo_prior_matching.py rank queries.npz references.npz v7_gallery.npz ranking.csv --checkpoint v7_reference.pt
  python geo_prior_matching.py rank queries.npz references.npz v7_gallery.npz visual.csv --checkpoint v7_reference.pt --weight 0

  默认使用归档的 v10 自适应权重。也可在 queries.npz 中提供与网格对齐的 probabilities，
  此时可省略 --checkpoint。输出融合首选、纯视觉前三、首选坐标及权重。
  CPU 可运行，DHLab 上可传 --device cuda:0。

几何核验
  python geo_prior_matching.py verify ranking.csv query_images.csv reference_images.csv verified.csv --pairs pairs.csv

  查询图片 CSV 列为 id,path，参考图片 CSV 列为 id,path,x,y。默认使用冻结的 v22
  门槛，在融合首选和纯视觉前三中做 RootSIFT 双向匹配与 RANSAC，按核验分数选择。
  --policy v10_only 仅检查融合首选。未通过的查询保留在输出中，其预测坐标留空。
  v22 notebook 包含阈值校准、高清对照及正式评估，v59 notebook 包含跨站核验对照。

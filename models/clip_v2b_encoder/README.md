# v2B image encoder

The CLIP ViT-L/14 encoder shared by the three approaches.

- `Region_Class_v2.ipynb`: trains the variants; `B_tune2` (last two vision blocks unfrozen, 5 epochs, best epoch chosen on validation median error) is v2B.
- `Region_Class_v6_factorial_hierarchy.ipynb`: loads `B_tune2.pt` and writes the 768-d float16 feature cache `v2B_6dc10602ae1e0189ecc4` (269,846 photos). The same notebook also runs later classifier experiments.

Both notebooks use absolute DHLab paths. Cell outputs have been cleared.

# Morphology & Connected-Components Lab

Self-contained OpenCV & NumPy lab that synthesizes a deterministic `512×384` binary scene of `8` geometric shapes with zero external image assets. Corrupts it with `90` well-spaced `2×2` background specks and `5` interior `2×2` pinholes per shape, then compares **Erosion**, **Dilation**, **Opening**, **Open → Close**, **Morphological Gradient**, **Top-Hat** (on a synthetic diagonal lighting ramp from `35` to `180` with `+75` object contrast), and `cv2.connectedComponentsWithStats`, scoring every cleanup stage against the exact ground-truth mask. Built for CSE381 at MSA University.

![3x3 diagnostic panel showing ground truth, noisy mask, erosion, dilation, opening, open-close, morphological gradient, Top-Hat lighting correction, and labeled connected components](demo.jpg)

## Results (`512×384` Synthetic Mask, `seed = 42`)

### Stage-by-Stage Segmentation Metrics

| Stage | Structuring Element | Components | IoU | Dice/F1 | Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Ground Truth | — | `8` | `1.000` | `1.000` | — |
| Noisy Input | `90` specks + pinholes | `98` | `0.987` | `[paste from Colab]` | — |
| Erosion | `5×5` ellipse | `8` | `[paste from Colab]` | `[paste from Colab]` | `[paste from Colab]` |
| Dilation | `5×5` ellipse | `98` | `[paste from Colab]` | `[paste from Colab]` | `[paste from Colab]` |
| Opening | `5×5` ellipse | `8` | `0.995` | `[paste from Colab]` | `[paste from Colab]` |
| **Open → Close** | `5×5` ellipse | **`8`** | **`0.999`** | `[paste from Colab]` | `[paste from Colab]` |

*(Also computed in the script: `3×3` ellipse Morphological Gradient and `95×95` rectangular Top-Hat on the uneven-illumination grayscale test image.)*

### Connected Components Readout (`Open → Close` Mask)

| ID | Shape | Area (`px`) |
| :---: | :--- | :---: |
| `#1` | Circle (`r = 40`) | `5023` |
| `#2` | Rectangle (`91×75` incl.) | `6817` |
| `#3` | Diamond (`89×89` incl.) | `3953` |
| `#4` | Rotated ellipse (`46, 30`, `-20°`) | `4428` |
| `#5` | Regular hexagon (`r = 42`) | `4645` |
| `#6` | Triangle (`101×87` incl.) | `4419` |
| `#7` | Rectangle (`97×57` incl.) | `5521` |
| `#8` | Circle (`r = 38`) | `4511` |

*(Run the CLI locally or paste the Colab stdout readout to add `Centroid (x,y)`, `BBox (x,y,w,h)`, `FillRatio`, `Precision`, `Recall`, and `Time(ms)`.)*

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/morphology-components-lab.git](https://github.com/MohamedAshraf760/morphology-components-lab.git)
cd morphology-components-lab
pip install -r requirements.txt
python morphology_lab.py
```
Optional flags:
```bash
python morphology_lab.py --seed 42 --specks 90 --pinholes 5 --kernel-size 5 --grad-kernel-size 3 --tophat-kernel-size 95
```
Output written to `outputs/morph_panel.jpg`.

## What I learned
Standalone erosion and dilation solve opposite half-problems: `Erosion 5×5` wipes out all `90` background specks (`98 → 8` components) while enlarging interior pinholes and shrinking objects, whereas `Dilation 5×5` seals pinholes while bloating every speck (`98` components). Chaining **Opening → Closing** with the same `5×5` elliptical kernel recovers the exact `8`-object count and lifts IoU from `0.987` to `0.995` (after Opening) and `0.999` (after Closing), leaving only minor corner rounding on sharp polygon vertices — e.g., losing `2 px` at each of the `4` corners on both rectangles (`6825 → 6817 px` and `5529 → 5521 px`) and `8 px` total across the diamond tips (`3961 → 3953 px`). On the uneven-lighting test, a `95×95` rectangular Top-Hat kernel flattened the diagonal background ramp (`35 → 180`) while preserving all `8` foreground shapes because each shape fits under `95 px` in at least one dimension (preventing the kernel from fitting inside any object).

## Built with
Python · OpenCV · NumPy

## License
MIT

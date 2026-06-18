# Legacy Utilities

These scripts are kept for reference only and are not part of the main DIG-MambaNet reproduction workflow.

- `find_hard.py` depends on private modules such as `dataset.Fetus` and `eca_unet`.
- `dp_loss.py` imports `model.dp_unet`, which is not included in this release.
- `format_conversion.py` depends on `libtiff` and deprecated `scipy.misc` image APIs.


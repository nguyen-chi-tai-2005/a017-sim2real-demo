# Archived Lead 2 experiments

Old exploratory outputs are stored as verified ZIP files to reduce workspace
file clutter. ZIP entries retain their original experiment folder name. The
manifest records original file counts, byte sizes, SHA256 and CRC verification.

| Archive | Original files | Content |
| --- | ---: | --- |
| `lead2_protection_pilot.zip` | 48 | Initial two-image mask pilot |
| `lead2_demo40.zip` | 580 | Full SD1.5 strength 0.30/0.40 ablation |
| `lead2_hybrid_fda_s020.zip` | 297 | First FDA-to-ControlNet pilot |
| `lead2_hybrid_geometry_diagnostics.zip` | 473 | VAE controls and padding diagnostics |

Current outputs remain unpacked:

- `../lead2_background_hybrid/`: FDA objects + diffusion background.
- `../lead2_lora_pilot/`: actual LoRA training, retained step-64 resume checkpoint,
  adapter, logs and paired inference/metrics.
- Team Week 1 baselines and prelabels are unchanged.

Restore one experiment from the project root when needed:

```powershell
Expand-Archive -LiteralPath outputs/archives/lead2_demo40.zip -DestinationPath outputs
```

To rerun the background composition, restore both the FDA and geometry archives:

```powershell
Expand-Archive -LiteralPath outputs/archives/lead2_hybrid_fda_s020.zip -DestinationPath outputs
Expand-Archive -LiteralPath outputs/archives/lead2_hybrid_geometry_diagnostics.zip -DestinationPath outputs
```

The original unpacked folders were sent to Recycle Bin only after ZIP CRC/count
verification. Archives are local generated artifacts excluded from Git; keep
them available separately if sharing old experiment outputs. Code, current
results, documentation and the archive manifest remain in the workspace.

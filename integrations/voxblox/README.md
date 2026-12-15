# Voxblox Integration

This directory captures the complete Voxblox source overlay used by the
validated WarpVox online runner.

## Upstream Base

- Repository: `https://github.com/ethz-asl/voxblox.git`
- Commit: `69bd4f8fc81b7a8029a6be8bbabe64ebda1126cf`

The overlay contains the TSDF/mesh metadata hooks, WarpVox support-cache and
incremental-map services, Kimera launch files, the `warpvox_continuous.launch`
server used by `scripts/run_continuous.sh`, and the RViz mesh-reset handling
used by the current Docker environment. Generated files, maps, bags, logs, and
container build artifacts are intentionally excluded.

## Apply

From this repository:

```bash
./integrations/voxblox/apply_overlay.sh /path/to/voxblox
```

The target checkout must be at the upstream commit above. The script checks the
commit before copying files and refuses to modify a dirty checkout unless
`WARPVOX_ALLOW_DIRTY_VOXBLOX=1` is set.

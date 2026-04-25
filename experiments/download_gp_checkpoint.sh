#!/bin/bash
# ============================================================================
# Download Vesuvius Grand Prize Winner TimeSformer checkpoint
# Source: https://github.com/younader/Vesuvius-Grandprize-Winner
# Weights: https://drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp
# ============================================================================
set -euo pipefail

DEST_DIR="./checkpoints/gp_winner"
mkdir -p "$DEST_DIR"

echo "Downloading GP Winner TimeSformer checkpoint..."
echo "Target: $DEST_DIR/timesformer_weights.ckpt"
echo ""

# The canonical weights file in the Google Drive folder
# File ID extracted from the shared Drive folder
GDRIVE_FOLDER_ID="1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp"

# Try gdown to list and download from the folder
python -c "
import gdown, os, sys

dest_dir = '$DEST_DIR'
folder_id = '$GDRIVE_FOLDER_ID'
ckpt_path = os.path.join(dest_dir, 'timesformer_weights.ckpt')

if os.path.exists(ckpt_path):
    size_mb = os.path.getsize(ckpt_path) / 1e6
    print(f'Checkpoint already exists: {ckpt_path} ({size_mb:.1f} MB)')
    sys.exit(0)

print(f'Downloading from Google Drive folder: {folder_id}')
try:
    # Download entire folder
    gdown.download_folder(
        id=folder_id,
        output=dest_dir,
        quiet=False,
        use_cookies=False,
    )
    # Find the .ckpt file
    for f in os.listdir(dest_dir):
        if f.endswith('.ckpt'):
            print(f'Downloaded: {os.path.join(dest_dir, f)}')
    print('Download complete.')
except Exception as e:
    print(f'gdown folder download failed: {e}')
    print('')
    print('MANUAL DOWNLOAD INSTRUCTIONS:')
    print('1. Open: https://drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp')
    print('2. Download the .ckpt file')
    print(f'3. Save as: {ckpt_path}')
    sys.exit(1)
"

echo ""
echo "Checkpoint location: $DEST_DIR"
ls -lh "$DEST_DIR"/
#!/bin/bash
# Download IU X-Ray dataset
set -e
echo "Downloading IU X-Ray dataset..."
python src/data/download_iu_xray.py --data_dir ./data/iu_xray
echo "Download complete."

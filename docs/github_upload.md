# GitHub Upload Guide

Use these commands from the project directory after creating an empty GitHub repository named `mot20-yolov8-crowd-detection`.

```powershell
cd E:\scau\申请\mot20-yolov8-crowd-detection
git init
git add .
git commit -m "Initial MOT20 YOLOv8 project scaffold"
git branch -M main
git remote add origin https://github.com/van233666/mot20-yolov8-crowd-detection.git
git push -u origin main
```

Before pushing, check what will be uploaded:

```powershell
git status
git ls-files
```

Do not commit:

- MOT20 raw images
- Converted datasets
- Model weights such as `best.pt`
- Company internship data
- Any private personal files

If GitHub says the remote already contains a README, use:

```powershell
git pull --rebase origin main
git push -u origin main
```

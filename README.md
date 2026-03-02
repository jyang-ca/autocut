# autocut

라이브 원본 영상에서 `EDL(JSON)`을 중간 산출물로 생성하고, 이를 기반으로 편집 영상을 렌더링하는 파이프라인입니다.

## Quick Start

```bash
cd /Users/Jiho/Public/project/video_edit/autocut
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

필수 시스템 의존성:
- `ffmpeg`
- `ffprobe`
- `yt-dlp`
- `node` (YouTube JS challenge 대응용)

권장 Python 패키지:
- `yt-dlp-ejs` (`python -m pip install -U yt-dlp-ejs`)

## Pipeline

```bash
python -m autocut download --pairs data/pairs.json
# 403이 나면 브라우저 쿠키 사용:
python -m autocut download --pairs data/pairs.json --cookies-from-browser chrome
# 포맷을 낮춰 빠르게 받으려면 (권장 v1):
python -m autocut download --pairs data/pairs.json --cookies-from-browser chrome --format 18
python -m autocut preprocess --pairs data/pairs.json
export OPENAI_API_KEY="YOUR_KEY"
# 먼저 1개 pair로 검증
python -m autocut transcribe-pairs --pairs data/pairs.json --pair-id 1 --transcript-backend openai --openai-model whisper-1 --force
# 검증 후 전체 실행
python -m autocut transcribe-pairs --pairs data/pairs.json --transcript-backend openai --openai-model whisper-1
python -m autocut extract-teacher-edl --pairs data/pairs.json
python -m autocut build-context --pairs data/pairs.json --out data/models/context_policy.json
python -m autocut build-style --pairs data/pairs.json --out data/models/style_stats.json
python -m autocut train-highlight --pairs data/pairs.json --out data/models/highlight_lgbm.txt
```

신규 라이브 편집:

```bash
python -m autocut edit \
  --live-url "https://youtu.be/XXXX" \
  --model data/models/highlight_lgbm.txt \
  --style data/models/style_stats.json \
  --out outputs/auto.mp4 \
  --transcript-backend openai --openai-model whisper-1 \
  --cookies-from-browser chrome --js-runtimes node --format 18
```

## Debug

```bash
python -m autocut plot-alignment --mapping data/proc/001/mapping.json --out outputs/align_001.png
python -m autocut preview-reframe --live data/raw/001/live.mp4 --edl data/proc/001/teacher_edl.json --out outputs/reframe_preview_001.mp4
python -m autocut reproduce-teacher --pairs data/pairs.json --pair-id 1 --out-root outputs/teacher_repro
```

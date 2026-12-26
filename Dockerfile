FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .
# The +cpu builds leave out several GB of GPU libraries.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu torchvision==0.21.0+cpu -r requirements.txt

# Draws the labelled images and trains the photo model on them.
FROM base AS train
COPY data/images/generate_dataset.py data/images/
COPY vision_model vision_model
RUN python data/images/generate_dataset.py && python vision_model/train.py --cnn-only --min-accuracy 0.9

FROM base
RUN useradd --system vehicleai
COPY app.py advisor.py matcher.py ./
COPY static static
COPY data/text/generate_dataset.py data/text/
COPY vision_model/cnn_from_scratch.py vision_model/
COPY --from=train /app/model_checkpoints/cnn_scratch.pt model_checkpoints/
USER vehicleai
ENV HOST=0.0.0.0 PORT=8000 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Give the memory of a finished photo back, instead of keeping some for every thread.
ENV MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000
EXPOSE 8000
CMD ["python", "app.py"]

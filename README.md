# Urdu Image Captioning

Vision-language captioning system that takes an image and generates an Urdu description.

## Main Components

- Dataset: `umairhassan02/urdu-translated-coco-captions-subset`
- Encoder: `google/vit-base-patch16-224`
- Decoder: `facebook/mbart-large-50`
- Frontend: Streamlit

## Training

```bash
python -m src.train --config configs/config.yaml
```

The best checkpoint is saved to `models/best_checkpoint/`.

## Evaluation

```bash
python -m src.evaluate --checkpoint models/best_checkpoint --max-samples 100
```

Add `--clip-score` to compute image-text alignment. CLIP scoring is slower and less reliable for Urdu than text metrics because standard CLIP text encoders are English-heavy.

## App

```bash
streamlit run app/main.py
```

The Streamlit app loads captions only through `src/inference.py`.

"""Final-round predictions on one fixed validation image per CIFAR-10 class."""
import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


@torch.inference_mode()
def predict(model, inputs):
    model.eval()
    return model(inputs).softmax(dim=1).max(dim=1)


@torch.inference_mode()
def prediction_gallery(dataset, predictors, device):
    indices = [int(np.flatnonzero(dataset.labels == label)[0]) for label in range(len(CLASSES))]
    inputs = torch.stack([dataset[index][0] for index in indices]).to(device)
    examples = []
    for label, index in enumerate(indices):
        pixels = dataset.data[index].reshape(3, 32, 32).transpose(1, 2, 0)
        stream = BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        examples.append({"label": CLASSES[label], "validation_index": index,
                         "thumbnail": base64.b64encode(stream.getvalue()).decode("ascii"),
                         "predictions": {}})
    for name, predictor in predictors.items():
        scores, labels = predictor(inputs)
        for example, score, label in zip(examples, scores.tolist(), labels.tolist(), strict=True):
            example["predictions"][name] = {"label": CLASSES[label], "score": score}
    return examples

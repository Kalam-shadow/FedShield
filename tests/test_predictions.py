import base64
from functools import partial
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from fedshield.predictions import CLASSES, predict, prediction_gallery
from fedshield.training import CifarDataset


def test_gallery_aligns_pixels_labels_and_independent_model_outputs():
    labels = np.repeat(np.arange(10)[::-1], 2)
    pixels = np.zeros((len(labels), 3, 32, 32), dtype=np.uint8)
    pixels[:, 0] = labels[:, None, None]
    dataset = CifarDataset(pixels.reshape(len(labels), -1), labels)
    models = {}
    for label, name in enumerate(("client-0", "client-1", "combined")):
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
        with torch.no_grad():
            model[1].weight.zero_()
            model[1].bias.zero_()
            model[1].bias[label] = 4
        models[name] = partial(predict, model)

    examples = prediction_gallery(dataset, models, torch.device("cpu"))
    assert [e["label"] for e in examples] == list(CLASSES)
    for label, example in enumerate(examples):
        assert example["validation_index"] == 2 * (9 - label)
        with Image.open(BytesIO(base64.b64decode(example["thumbnail"]))) as image:
            assert image.getpixel((0, 0)) == (label, 0, 0)
        for index, name in enumerate(models):
            assert example["predictions"][name]["label"] == CLASSES[index]
            assert 0.85 < example["predictions"][name]["score"] < 0.87

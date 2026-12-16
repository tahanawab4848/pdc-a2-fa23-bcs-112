import argparse

import torch
from torchvision import models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 101)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()
    torch.onnx.export(
        model,
        torch.randn(1, 3, 224, 224),
        args.output,
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    main()

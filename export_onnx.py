import torch
from torchvision import models

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 101)
checkpoint = torch.load("/work/model.pt", map_location="cpu")
model.load_state_dict(checkpoint.get("model_state", checkpoint))
model.eval()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy,
    "/work/model.onnx",
    input_names=["image"],
    output_names=["logits"],
    opset_version=17,
    dynamo=False,
)
print("exported /work/model.onnx")

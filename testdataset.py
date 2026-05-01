from datasets import load_dataset

dataset = load_dataset(
    "umairhassan02/urdu-translated-coco-captions-subset"
)

print(dataset)

print("\nFirst Sample:\n")
print(dataset["train"][0])
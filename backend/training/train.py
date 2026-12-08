import json

from app.services.training import train_models


if __name__ == "__main__":
    print(json.dumps(train_models(), indent=2))


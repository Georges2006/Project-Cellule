from medmnist import PathMNIST

train_data = PathMNIST(split="train", size = 128 , download=True)
validation_data = PathMNIST(split="val", size = 128 ,  download=True)
test_data = PathMNIST(split="test", size = 128 ,  download=True)
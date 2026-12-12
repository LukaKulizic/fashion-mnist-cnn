
import torch
import torch.nn as nn


class FashionCNN(nn.Module):
    """
    Konvoluciona neuronska mreža za klasifikaciju Fashion MNIST slika.
    """

    def __init__(self, num_classes=10):
        super(FashionCNN, self).__init__()

        # Konvolucioni deo mreže
        self.features = nn.Sequential(
            # Prvi konvolucioni sloj
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Drugi konvolucioni sloj
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Potpuno povezani deo mreže
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # Provera rada modela
    model = FashionCNN()

    test_images = torch.randn(64, 1, 28, 28)
    predictions = model(test_images)

    print("CNN model je uspešno kreiran!")
    print("Dimenzije ulaznih slika:", test_images.shape)
    print("Dimenzije izlaza modela:", predictions.shape)

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Ukupan broj parametara:", total_parameters)

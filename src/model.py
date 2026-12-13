
import torch
import torch.nn as nn


class FashionCNN(nn.Module):
    """
    Fleksibilna CNN arhitektura za klasifikaciju Fashion MNIST slika.
    """

    def __init__(
        self,
        conv_channels=(32, 64),
        fc_units=128,
        dropout=0.25,
        num_classes=10
    ):
        super(FashionCNN, self).__init__()

        # Konvolucioni deo mreže
        layers = []
        in_channels = 1

        for out_channels in conv_channels:
            layers.extend([
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1
                ),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ])

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Izračunavanje dimenzija nakon konvolucionih slojeva
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 28, 28)
            flattened_size = self.features(dummy_input).numel()

        # Potpuno povezani deo mreže
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, fc_units),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(fc_units, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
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

    # Provera dodatne konfiguracije
    alternative_model = FashionCNN(
        conv_channels=(16, 32),
        fc_units=64,
        dropout=0.5
    )

    alternative_predictions = alternative_model(test_images)

    print("\nAlternativna CNN konfiguracija:")
    print("Dimenzije izlaza:", alternative_predictions.shape)

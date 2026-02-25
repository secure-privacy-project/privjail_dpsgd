
import privjailNN
import torch
import torchvision.transforms.v2 as transforms
import torchvision.datasets

from modelzoo import ModifiedResnet



lr = .1
target_batch_size = 128
max_physical_batch_size = target_batch_size*2
delta = 1e-6



if __name__ == "__main__":

    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

    print(f"{device=}")

    # Load the MNIST dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RGB() # convert from 1 channel to 3 channels
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=256, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)



    # Initialize the model and optimizer
    # model = torchvision.models.resnet18(num_classes=10, pretrained=False)
    # model = ModifiedResnet.resnet18(num_classes=10, pretrained=False)
    model = ModifiedResnet.resnet18(pretrained=True)
    model.fc = torch.nn.Linear(model.fc.in_features, 10) # modify the last layer to fit the MNIST dataset
    
    dpsgd = privjailNN.DPSGD(
        base_model = model,
        learning_rate = lr,
        loss_fn = torch.nn.CrossEntropyLoss(),
        device = device,
        target_epsilon = 10.0,
        num_epochs = 1,
        max_grad_norm = 1.0
        )



    # Wrap the training data loader with PrivacyTraceDataLoader to track the privacy budget
    dpsgd.set_train_loader(train_loader, 
                           target_batch_size=target_batch_size, 
                           max_physical_batch_size=max_physical_batch_size,
                           delta=delta,
                           epsilon_limit = 10.1)

    model.to(device)

    # gradient is not calculated in the user side
    for name, param in model.named_parameters():
        param.requires_grad = False

#   # the user can peek the training process by providing a callback function to the fit() function, which will be called after each iteration with the current privacy budget and other information, thus it is safe to release to the user, as it does not contain any private information. Note that the user cannot get the training loss or accuracy of each iteration, as they are private information that can cause privacy leakage, thus they are not included in the callback function.
#   dpsgd.fit(lambda d: print(f"Epoch {d['epoch']} Iter {d['iter']} completed. Privacy budget spent: {d['epsilon']:.2f}"))

    with torch.no_grad(): # the user can only get the noised gradients, which is the only information that the user can get, thus it is safe to release to the user
        for res in dpsgd.fit():
            # get noised grad
            grad = res["grad"]
            # stochastic gradient descent
            for name, param in model.named_parameters():
                param -= grad[name] * lr # update the model with the noised gradients, which is the only information that the user can get, thus it is safe to release to the user
            print(f"Epoch {res['epoch']} Iter {res['iter']} completed. Peeked batch size: {res['_batch_size']}, privacy budget spent: {res['epsilon']:.2f}, Training loss: {res['loss']:.4f}", end="\r")
        
            if res["iter"] % 10 == 0:
                # evaluate the model on the test set every 10 iterations
                correct = 0
                total = 0
                for x, y in test_loader:
                    x = x.to(device)
                    y = y.to(device)
                    outputs = model(x)
                    _, predicted = torch.max(outputs.data, 1)
                    total += y.size(0)
                    correct += (predicted == y).sum().item()
                print(f"Test Accuracy: {100 * correct / total:.2f}% ")

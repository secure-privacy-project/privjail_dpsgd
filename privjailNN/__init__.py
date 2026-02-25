""" 
Privjail + Opacus + torch for forced differentially-private stochastic gradient descent (DP-SGD) model training.

**Outline**

torchvision is used internally in Privjail to calculate a neural network model, incorporate with Opacus grad sampler.

torchvision models pre-trained weights are regarded as SAFE -- that is, no privacy concern with them.  It is equivalent to setting the 'sensitivity' of these weights as zero.

On the other hand, any dataset given by sensitive providers are UNSAFE, as well as any model gradients calculated from the dataset.  However, model gradients can go out of the jail after it is polluted with appropriate noise.

Thus, we need some implementations; 

1. loader of the sensitive data [derivative class of Torch.Dataloader]
2. loader of any un-differentially-privatized model
3. torch model trainer with a hook function (called once per iteration) or generator (yielded once per iteration) to release the noised gradients and the noised model to the user, while keeping the original gradients and the training loss private.

Shouhei Hanaoka @ utrad-ical

 """




from typing import TypeVar, Generic, Iterable, Sequence, Callable, Any, Optional, Union, Generator

import copy

import torch
import opacus
import opacus.validators.module_validator
import opacus.utils.batch_memory_manager
import opacus.optimizers
import opacus.accountants.utils
import opacus.data_loader
from opacus.utils.uniform_sampler import (
    DistributedUniformWithReplacementSampler,
    UniformWithReplacementSampler,
)

class PrivacyTraceDataLoader(torch.utils.data.DataLoader):
    def __init__(self, 
                 data_loader : torch.utils.data.DataLoader, 
                 target_batch_size : int, 
                 delta : float, 
                 max_physical_batch_size : Optional[int] = None,
                 max_epsilon : Optional[float] = None,
                 noise_multiplier : Optional[float] = None,
                 distributed : bool = False,
                 generator : Optional[torch.Generator] = None,
                 **kwargs
                 ):

        self.distributed = distributed

        self.mother_data_loader = data_loader
        self.max_epsilon = max_epsilon
        self.delta = delta

        self.epsilon = 0.0
        self.noise_multiplier = noise_multiplier 

        self.target_batch_size = target_batch_size
        self.max_physical_batch_size = max(target_batch_size, 4) * 2 if max_physical_batch_size is None else max_physical_batch_size
        
        self.sample_rate = target_batch_size / len(data_loader.dataset)
        self.history = [] # a list of tuples of (noise_multiplier, sample_rate, iter) for each step, which can be used for debugging and logging

        self.accountant = opacus.accountants.utils.create_accountant("prv")

        if distributed:
            batch_sampler = DistributedUniformWithReplacementSampler(
                total_size=len(data_loader.dataset),  # type: ignore[assignment, arg-type]
                sample_rate=self.sample_rate,
                generator=generator,
            )
        else:
            batch_sampler = UniformWithReplacementSampler(
                num_samples=len(data_loader.dataset),  # type: ignore[assignment, arg-type]
                sample_rate=self.sample_rate,
                generator=generator,
            )

        super().__init__(
            dataset = data_loader.dataset,
            batch_sampler = batch_sampler,
            collate_fn = data_loader.collate_fn,
            drop_last = data_loader.drop_last,
            generator = data_loader.generator if hasattr(data_loader, "generator") else None,
            **kwargs
        )

    def __iter__(self):
        assert self.noise_multiplier is not None, "noise_multiplier must be set before iterating"
        for batch in super().__iter__():
            assert(len(batch) < self.max_physical_batch_size), f"batch size {len(batch)} exceeds max_physical_batch_size {self.max_physical_batch_size}, which can cause out-of-memory error. Please set max_physical_batch_size to a value larger than the batch size of the data loader, but smaller than the maximum batch size that your GPU can handle, to avoid out-of-memory error while maximizing the training efficiency."
            # add history
            if(len(self.history) == 0):
                self.history.append([self.noise_multiplier, self.sample_rate, 1])
            elif(self.history[-1][0] == self.noise_multiplier and self.history[-1][1] == self.sample_rate):
                self.history[-1][2] += 1
            else:
                self.history.append((self.noise_multiplier, self.sample_rate, 1))
            # calc epsilon
            self.accountant.history = self.history
            try:
                self.epsilon = self.accountant.get_epsilon(self.delta)
            except Exception:
                self.epsilon = float('nan')
            if(self.max_epsilon is not None and self.epsilon > self.max_epsilon):
                raise StopIteration(f"Privacy budget exceeded: epsilon {self.epsilon:.2f} > max_epsilon {self.max_epsilon:.2f}")
            yield batch

    def __len__(self):
        return super().__len__()
    
    def get_privacy_budget(self):
        return self.epsilon



class DPSGD:

    def __init__(self, 
                 base_model : torch.nn.Module, 
                 loss_fn : torch.nn.Module,
                 device : torch.device,
                 target_epsilon : float,
                 num_epochs : int,        
                 *,
                 optimizer : torch.optim.Optimizer = torch.optim.SGD,
                 learning_rate : float = 0.01, 
                 max_grad_norm : float = 1.0
                 ):

        self.model = opacus.validators.module_validator.ModuleValidator.fix_and_validate(copy.deepcopy(base_model)) # validate the model, if the model is not valid, it can cause privacy leakage
        self.optimizer = optimizer(self.model.parameters(), lr=learning_rate)
        self.loss_fn = loss_fn
        self.device = device
        self.target_epsilon = target_epsilon
        self.max_grad_norm = max_grad_norm
        self.num_epochs_per_entire_data = num_epochs

        self._inputs = None
        self._labels = None
        self.current_noised_grad = None

        self._train_loader = None
        self._dataset = None

    def hook_fn(self, *args, **kwargs):
        NotImplementedError("hook_fn is not implemented. Please implement it in a subclass of DPSGD.")
        pass

    def set_train_loader(self, 
                         train_loader : torch.utils.data.DataLoader,
                         target_batch_size : int,
                         max_physical_batch_size : int, 
                         delta : float,
                         epsilon_limit : Optional[float] = None
                         ) -> None:
        if not isinstance(train_loader, PrivacyTraceDataLoader):
            self._train_loader = PrivacyTraceDataLoader(
                data_loader = train_loader,
                target_batch_size = target_batch_size,
                max_physical_batch_size = max_physical_batch_size,
                delta = delta,
                max_epsilon = epsilon_limit,
                noise_multiplier = None # noise_multiplier will be set in the fit() function when the privacy engine is initialized, as it depends on the target_epsilon, sample_rate and num_epochs
            )
        else:
            self._train_loader = train_loader
            self._train_loader.target_batch_size = target_batch_size
            self._train_loader.max_physical_batch_size = max_physical_batch_size
            self._train_loader.delta = delta
            self._train_loader.sample_rate = target_batch_size / len(self._train_loader)

        self.num_iterations_per_epoch = len(self._train_loader) // target_batch_size
        self.num_iterations = self.num_epochs_per_entire_data * self.num_iterations_per_epoch

    def fit(self, 
            hook_fn : Optional[Callable] = None
            ) -> float | Generator[dict]:
        privacy_engine = opacus.PrivacyEngine()

        self.noise_multiplier = opacus.accountants.utils.get_noise_multiplier(
            target_epsilon=self.target_epsilon,
            target_delta=self._train_loader.delta,
            sample_rate=self._train_loader.sample_rate,
            epochs=self.num_epochs_per_entire_data,
            accountant="prv"
        )

        _model, optimizer, _ = privacy_engine.make_private(
            module = self.model,
            optimizer = self.optimizer,
            data_loader = self._train_loader,
            noise_multiplier = self.noise_multiplier,
            max_grad_norm = self.max_grad_norm,
            target_delta = self._train_loader.delta,
            epochs = self.num_iterations
        )

        _private_train_loader = self._train_loader
        _private_train_loader.noise_multiplier = self.noise_multiplier

        print(f"Finished making the model private with target epsilon {self.target_epsilon}, noise_multiplier {optimizer.noise_multiplier}, max_grad_norm {self.max_grad_norm}, delta {self._train_loader.delta}, target batch size {self._train_loader.target_batch_size}, max physical batch size {self._train_loader.max_physical_batch_size}")

        # hook
        optimizer.privacy_model = _model

        original_step_fn = optimizer.step_hook
        
        def step_hook(self_optimizer : opacus.optimizers.DPOptimizer):
            # this hook is called after the optimizer.step() is called, thus the model has been updated with the noised gradients, and the noised gradients are also available in the optimizer. Note that only the noised gradients and the noised model can be safely released to the user, other information such as the original gradients and the loss value of this iteration should not be released to the user, as they can cause privacy leakage. Thus, only the noised gradients and the noised model are included in the default result dictionary, other information are included in the result dictionary with a prefix of "_", which indicates that they are private information and should not be used for any purpose other than debugging.
            current_noised_grad = {}
            assert(len(self_optimizer.privacy_model.state_dict().keys()) == len(self_optimizer.params)), "the number of parameters in the model should be the same as the number of parameters in the optimizer, otherwise it can cause privacy leakage"
            for i, name in enumerate(self_optimizer.privacy_model.state_dict().keys()):
                current_noised_grad[name] = self_optimizer.params[i].grad.detach().clone()
            self.current_noised_grad = current_noised_grad
            # call original hook function if exists
            original_step_fn(self_optimizer)

        optimizer.attach_step_hook(step_hook)



        _model.to(self.device)

        # warning: opacus.utils.batch_memory_manager.BatchMemoryManager is not supported

        if 1:
            _memory_safe_data_loader = _private_train_loader
            
            _model.train()
            with torch.enable_grad():

                for epoch in range(self.num_epochs_per_entire_data):
                    for i, _data in enumerate(_memory_safe_data_loader):
                        assert len(_data) == 2, "data should be a tuple of (inputs, labels)"
                        _inputs, _labels = _data
                        _inputs = _inputs.to(self.device)
                        _labels = _labels.to(self.device)
                        _outputs = _model(_inputs)
                        _loss = self.loss_fn(_outputs, _labels)

                        optimizer.zero_grad()
                        _loss.backward()

                        # opacus now records per-sample gradients on each parameter
                        # tensor in ``param.grad_sample``.  Collect them into a dict
                        # keyed by parameter name so the hook consumer can inspect
                        # original gradients if needed.
                        _grad_samples = {}
                        for name, param in _model.named_parameters():
                            if hasattr(param, "grad_sample") and param.grad_sample is not None:
                                assert(name[:8] == "_module.")
                                _grad_samples[name[8:]] = param.grad_sample.detach()

                        # watch your step
                        optimizer.step()

                        # the noised gradients are available in the optimizer after the step() is called, and they are also passed to the step_hook function, thus can be safely released to the user, as they are noised and cannot cause privacy leakage. Note that the original gradients before noise addition are not available to the user, thus cannot cause privacy leakage.
                        assert(self.current_noised_grad is not None), "current_noised_grad should be set in the step_hook function, which is called after the optimizer.step() is called, thus the noised gradients are available in the optimizer and can be safely released to the user, as they are noised and cannot cause privacy leakage. Note that the original gradients before noise addition are not available to the user, thus cannot cause privacy leakage."
                        noised_grad = {}
                        for name, value in self.current_noised_grad.items():
                            assert(name[:8] == "_module.")
                            noised_grad[name[8:]] = value.detach()

                        optimizer.zero_grad() # erase the gradients of the model, otherwise it can be peeked by the user through the reference of the model, which can cause privacy leakage

                        # epsilon computation can fail when the accountant encounters
                        # numerical issues (e.g. very small dataset / delta).  Catch
                        # the exception and return NaN instead of crashing.
                        current_eps = _private_train_loader.get_privacy_budget()

                        # result dictionary to be passed to the hook function, which can be used for any purpose, such as logging, debugging, etc. Note that only the noised gradients and the noised model can be safely released to the user, other information such as the original gradients and the loss value of this iteration should not be released to the user, as they can cause privacy leakage. Thus, only the noised gradients and the noised model are included in the default result dictionary, other information are included in the result dictionary with a prefix of "_", which indicates that they are private information and should not be used for any purpose other than debugging.
                        res = dict(
                            # non-private informations
                            epsilon=current_eps,
                            epoch=epoch,
                            iter=i,
                            grad=noised_grad, # the clipped, accumulated and noised gradients
                            loss=_loss.cpu().item(), # the loss value of this iteration
                            model=_model, # because the model is updated with the noised gradients, it is also noised, thus can be safely released to the user
                            # private informations (for debug use only, should not be used for any other purpose)
                            _loss=_loss,
                            _grad_samples=_grad_samples, # the per-sample original gradients
                            _inputs=_inputs,
                            _labels=_labels,
                            _outputs=_outputs,
                            _batch_size=_inputs.shape[0]
                        )

                        if hook_fn is not None:
                            hook_fn(res)
                        else:
                            yield res


                    
        return _private_train_loader.get_privacy_budget()


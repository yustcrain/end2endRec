# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import textwrap
import warnings
from collections import defaultdict
from typing import Any, Callable, Optional, Sized, Union
from unittest.mock import patch

import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from accelerate.utils.other import is_compiled_module
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from trl import apply_chat_template, is_conversational, maybe_apply_chat_template
# from trl import is_vllm_available
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl import SyncRefModelCallback
from trl import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, pad, selective_log_softmax

import random

from transformers import (
        is_wandb_available, 
        AutoTokenizer, 
        AutoModelForCausalLM,
        TemperatureLogitsWarper, 
        LogitsProcessorList,
        Trainer
    )

from LogitProcessor import ConstrainedLogitsProcessor
from transformers.generation import LogitsProcessor
import math

if is_peft_available():
    from peft import PeftConfig, get_peft_model

# if is_vllm_available():
    # from vllm import LLM, SamplingParams

if is_wandb_available():
    import wandb
# 奖励函数是一个可调用对象，接收提示词列表和补全列表，并返回奖励列表。
# 如果传入的是字符串，则将其视为模型 ID，并加载对应的预训练模型。
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatRandomSampler(Sampler):
    """
    将数据集中的每个索引重复 N 次的采样器。

    Args:
        data_source (`Sized`):
            要从中采样的数据集。
        repeat_count (`int`):
            每个索引的重复次数。
        seed (`Optional[int]`):
            用于复现采样结果的随机种子，仅影响此采样器。

    示例
    ```python
    >>> sampler = RepeatRandomSampler(["a", "b", "c", "d"], repeat_count=2)
    >>> list(sampler)
    [2, 2, 0, 0, 3, 3, 1, 1]
    ```
    """

    def __init__(self, data_source: Sized, repeat_count: int, seed: Optional[int] = None):
        self.data_source = data_source
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()  # 创建局部随机数生成器
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = [
            idx
            for idx in torch.randperm(self.num_samples, generator=self.generator).tolist()
            for _ in range(self.repeat_count)
        ]
        return iter(indexes)

    def __len__(self):
        return self.num_samples * self.repeat_count


class ReReTrainer(Trainer):
    """
    面向推荐任务的组相对策略优化（GRPO）训练器。该算法最初发表于
    [DeepSeekMath：突破开放语言模型的数学推理极限](https://huggingface.co/papers/2402.03300)。

    示例

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    def reward_func(completions, **kwargs):
        # 示例奖励函数，补全中不同字母的数量越多，奖励越高。
        return [float(len(set(completion))) for completion in completions]

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            要训练的模型，可通过以下方式指定。

            - 字符串形式的预训练模型 ID（模型托管于 huggingface.co 上的模型仓库），
              或包含模型权重的本地目录路径。模型权重由
              [`~transformers.PreTrainedModel.save_pretrained`] 保存，例如 `'./my_model_directory/'`。
              模型通过 [`~transformers.AutoModelForCausalLM.from_pretrained`] 加载，并使用
              `args.model_init_kwargs` 中的关键字参数。
            - [`~transformers.PreTrainedModel`] 对象。仅支持因果语言模型。
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            用于计算奖励的函数。计算时，将提示词和补全传给所有奖励函数，
            然后将各函数的奖励相加。支持以下形式。

            - 单个奖励函数，支持以下类型。
                - 字符串形式的预训练模型 ID（模型托管于 huggingface.co 上的模型仓库），
                或包含模型权重的本地目录路径。模型权重由
                [`~transformers.PreTrainedModel.save_pretrained`] 保存，例如 `'./my_model_directory/'`。
                模型使用 [`~transformers.AutoModelForSequenceClassification.from_pretrained`] 加载，传入 `num_labels=1` 和
                `args.model_init_kwargs` 中的关键字参数。
                - [`~transformers.PreTrainedModel`] 对象。仅支持序列分类模型。
                - 自定义奖励函数，接收提示词、生成的补全文本和数据集中的其他列，
                  并返回奖励列表。详情请参阅
                  [使用自定义奖励函数](#using-a-custom-reward-function)。
            - 奖励函数列表。每个元素均可独立采用上述任一种类型。
            同一列表中可混用模型 ID 字符串和自定义奖励函数等不同类型。
        args ([`GRPOConfig`]，可选，默认值为 `None`):
            此训练器的配置。设为 `None` 时使用默认配置。
        train_dataset ([`~datasets.Dataset`] 或 [`~datasets.IterableDataset`]):
            用于训练的数据集。必须包含 `"prompt"` 列，其他列会被忽略。
            支持以下样本格式。

            - [标准格式](dataset_formats#standard)，每条样本包含纯文本。
            - [对话格式](dataset_formats#conversational)，每条样本包含结构化消息，
              如角色和内容。
        eval_dataset ([`~datasets.Dataset`]、[`~datasets.IterableDataset`] 或 `dict[str, Union[Dataset, IterableDataset]]`):
            用于评估的数据集，须满足与 `train_dataset` 相同的要求。
        processing_class ([`~transformers.PreTrainedTokenizerBase`]，可选，默认值为 `None`):
            用于处理数据的类，必须使用左侧填充。设为 `None` 时，
            通过 [`~transformers.AutoTokenizer.from_pretrained`] 按模型名称加载。
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`，可选，默认值为 `None`):
            与 `reward_funcs` 中指定的奖励函数对应的处理类，支持以下形式。

            - 单个处理类，适用于 `reward_funcs` 仅包含一个奖励函数的情况。
            - 处理类列表，顺序和长度必须与 `reward_funcs` 一致。
            如果参数为 `None`，或列表中与某个 [`~transformers.PreTrainedModel`] 对应的元素
            为 `None`，则通过 [`~transformers.AutoTokenizer.from_pretrained`] 自动加载该模型的分词器。
            对于 `reward_funcs` 中的自定义奖励函数（非 [`~transformers.PreTrainedModel`]），
            `reward_processing_classes` 中对应的条目会被忽略。
        callbacks ([`~transformers.TrainerCallback`] 列表，可选，默认值为 `None`):
            用于自定义训练循环的回调列表。这些回调会添加到
            [Transformers 文档列出的默认回调](https://huggingface.co/docs/transformers/main_classes/callback)中。

            可用 [`~transformers.Trainer.remove_callback`] 方法
            移除某个默认回调。
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`，可选，默认值为 `(None, None)`):
            由优化器和学习率调度器组成的元组。默认对模型使用 [`AdamW`] 优化器，
            并通过 [`get_linear_schedule_with_warmup`] 创建由 `args` 配置的学习率调度器。
        peft_config ([`~peft.PeftConfig`]，可选，默认值为 `None`):
            用于封装模型的 PEFT 配置。设为 `None` 时跳过封装。
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        base_model: str,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,

        #* 采样
        add_gt: bool = False,
        dynamic_sampling: bool = False,
        beam_search: bool = False,
        length_penalty: float = 0.0,
        #* 评估
        test_during_training: bool = True,
        test_beam: int = 20,

        #* 损失
        dapo: bool = False,
        gspo: bool = False,

        #* 其他参数
        info_file: str = None,
        # logits_processor: Optional[LogitsProcessor] = None,
        prompt2history: dict[str, str] = None,
        history2target: dict[str, str] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        # 参数
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # 模型
        # 待训练的模型
        self.base_model = base_model
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype 已是 torch.dtype、"auto" 或 None
            elif isinstance(torch_dtype, str):  # torch_dtype 是除 "auto" 外的字符串
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # 梯度检查点与缓存不兼容，启用梯度检查点时禁用缓存
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # 参考模型
        if is_deepspeed_zero3_enabled():
            self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
        elif not is_peft_model(model):
            # 未提供 PEFT 配置时，基于初始模型创建参考模型。
            self.ref_model = create_reference_model(model)
        else:
            # 使用 PEFT 时，可禁用适配器以恢复初始模型，
            # 因此无需单独创建参考模型。
            self.ref_model = None

        # 数据处理类
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(self.base_model, padding_side="left")
            processing_class.pad_token = processing_class.eos_token


        # 奖励函数
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # 奖励权重
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # 奖励模型的数据处理类
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # 奖励模型根据输入序列最后一个非填充词元计算奖励。
                # 因此，需要将模型的填充词元 ID 设为数据处理类所用的填充词元 ID。
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # 数据整理器
        def data_collator(features):  # GRPO 无需整理批次数据
            return features

        # 训练参数
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # 对应 GRPO 论文中的 |o_i|
        print(f"max_completion_length: {self.max_completion_length}")
        self.num_generations = args.num_generations  # 对应 GRPO 论文中的 G
        self.use_vllm = args.use_vllm

        self.beta = args.beta
        

        # 训练器根据 "input_ids" 对应的输入张量的元素个数估算浮点运算次数（FLOPs）。
        # GRPO 采样数据提供的是 "prompt"，
        # 缺少 "input_ids"，因此训练器会发出警告，
        # 提示无法估算输入词元数量，也无法计算浮点运算次数。
        # 将模型 warnings_issued 字典中的 "estimate_tokens" 设为 True，
        # 标记该警告已发出，避免实际输出此警告。
        model.warnings_issued["estimate_tokens"] = True

        # 初始化指标记录
        self._metrics = defaultdict(list)   
        self.log_completions = args.log_completions

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.prompt2history = prompt2history
        self.history2target = history2target
        self.add_gt = add_gt
        self.beam_search = beam_search
        self.info_file = info_file
        self.temperature = args.temperature
        self.length_penalty = length_penalty
        self.test_during_training = test_during_training
        self.test_beam = test_beam
        self.dynamic_sampling = dynamic_sampling
        self.dapo = dapo
        self.gspo = gspo
        # self.logits_processor = logits_processor

        # 检查每设备训练或评估批大小乘以进程数后，能否被每条提示的生成次数整除
        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly "
                f"divisible by the number of generations per prompt ({self.num_generations}). Given the current train "
                f"batch size, the valid values for the number of generations are: {possible_values}."
            )
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly "
                    f"divisible by the number of generations per prompt ({self.num_generations}). Given the current "
                    f"eval batch size, the valid values for the number of generations are: {possible_values}."
                )

        # 为每个进程设置不同的随机种子。在 Transformers 中，
        # 如果 num_generations 超过 per_device_train_batch_size，这可以防止生成重复补全。
        # 使用 vLLM 时可跳过此步骤，这里统一设置以避免遗漏。
        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.accelerator.is_main_process:
                vllm_device = self.args.vllm_device
                if vllm_device == "auto":
                    if torch.cuda.device_count() == 1:
                        vllm_device = "cuda:0"  # 仅使用一块 GPU 训练时，与训练共享 cuda:0
                    else:
                        vllm_device = f"cuda:{self.accelerator.num_processes}"  # 选择下一个 GPU 索引
                # 检查所请求的设备是否可用
                if vllm_device.split(":")[0] == "cuda" and int(vllm_device.split(":")[1]) >= torch.cuda.device_count():
                    raise ValueError(
                        f"The requested device for vllm ({vllm_device}) is not available. You are likely using vLLM "
                        "without restricting the number of GPUs for training. Set the `--num_processes` argument to a "
                        "value lower than the number of GPUs available on your machine—typically, reducing it by one "
                        f"is sufficient. In your case: `--num_processes {torch.cuda.device_count() - 1}`."
                    )
                # 检查所请求的设备是否已被训练占用
                if vllm_device in {f"cuda:{idx}" for idx in range(self.accelerator.num_processes)}:
                    warnings.warn(
                        f"The requested device {vllm_device} is also being used for training. For higher throughput "
                        "and to avoid out-of-memory errors, it is recommended to use a dedicated device for vLLM. "
                        "If this is intentional, you may ignore this warning but should adjust "
                        "`vllm_gpu_memory_utilization` accordingly."
                    )
                # vLLM 与 Accelerate 不兼容，因此需要打补丁。
                # world_size_patch 确保 vLLM 模型放在指定设备上，
                # profiling_patch 跳过不适用于此处运行环境的测试。
                world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
                profiling_patch = patch(
                    "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None
                )
                with world_size_patch, profiling_patch:
                    self.llm = LLM(
                        model=model.name_or_path,
                        device=vllm_device,
                        gpu_memory_utilization=self.args.vllm_gpu_memory_utilization,
                        dtype=self.args.vllm_dtype,
                        # 自动前缀缓存保留已有请求的 KV 缓存，
                        # 新请求若与已有请求共享前缀，便可直接复用该前缀的 KV 缓存。
                        # 此处会从同一个提示词生成多条补全，因此可复用这些缓存。
                        enable_prefix_caching=True,
                        max_model_len=self.args.vllm_max_model_len,
                    )
                self.sampling_params = SamplingParams(
                    temperature=args.temperature,
                    max_tokens=self.max_completion_length,
                )

            self._last_loaded_step = 0  # 记录上次加载的步数，避免梯度累积期间重复加载

            # 使用 vLLM 时，由主进程负责加载模型权重，
            # 这可能导致进程不同步，使 DeepSpeed 在初始化时卡住。
            # 因此等 vLLM 完成初始化后，再同步所有进程。
            self.accelerator.wait_for_everyone()
        else:
            if self.beam_search:
                 #* 采样温度默认为 1.0
                print(f"self.temperature: {self.temperature}")
                self.generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    length_penalty=self.length_penalty,
                    num_beams=self.num_generations,
                    num_return_sequences=self.num_generations,
                    pad_token_id=processing_class.pad_token_id,
                    eos_token_id=processing_class.eos_token_id,
                    # temperature=self.temperature,
                    # do_sample=True, # if self.temperature > 1.0 else False,
                )
            else:
                self.generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    length_penalty=self.length_penalty,
                    do_sample=True,
                    temperature=args.temperature,
                    pad_token_id=processing_class.pad_token_id,
                    eos_token_id=processing_class.eos_token_id,
                )

        # 梯度累积需要缩放损失。父类通常根据模型是否接受损失相关的关键字参数
        # 来决定是否缩放。此处由训练器自行计算损失，
        # 因此将 self.model_accepts_loss_kwargs 设为 False，以启用缩放。
        self.model_accepts_loss_kwargs = False

        # 为模型添加标签
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            # print("Sync Begin")
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

        
        with open(self.info_file, 'r') as f:
            info = f.readlines()
            # 解析新格式，各列依次为 semantic_id、item_title、item_id，以制表符分隔
            semantic_ids = [line.split('\t')[0].strip() + "\n" for line in info]
            item_titles = [line.split('\t')[1].strip() + "\n" for line in info if len(line.split('\t')) >= 2]
            
            # 整理输入格式以便分词
            info_semantic = [f'''### Response:\n{_}''' for _ in semantic_ids]
            info_titles = [f'''### Response:\n{_}''' for _ in item_titles]

            info = info_semantic

        # with open(self.info_file, 'r') as f:
        #     info = f.readlines()
        #     info = ["\"" + _[:-len(_.split('\t')[-1])].strip() + "\"\n" for _ in info]
        #     info = [f'''### Response:\n{_}''' for _ in info]

        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.base_model.lower().find("llama") > -1: 
            prefixID = [tokenizer(_).input_ids[1:] for _ in info]
        else:
            prefixID = [tokenizer(_).input_ids for _ in info]
        
        if self.base_model.lower().find("gpt2") > -1:
            prefix_index = 4
        else:
            prefix_index = 3
            
        self.hash_dict = dict()
        # sasrec_dict = dict()
        for index, ID in enumerate(prefixID):
            ID.append(tokenizer.eos_token_id)
            for i in range(prefix_index, len(ID)):
                if i == prefix_index:
                    hash_number = self.get_hash(ID[:i])
                else:
                    hash_number = self.get_hash(ID[prefix_index:i])
                if hash_number not in self.hash_dict:
                    self.hash_dict[hash_number] = set()
                    # sasrec_dict[hash_number] = set()
                self.hash_dict[hash_number].add(ID[i])

        for key in self.hash_dict.keys():
            self.hash_dict[key] = list(self.hash_dict[key])

        self.test_generation_config = GenerationConfig(max_new_tokens=self.max_completion_length,
                                                            length_penalty=self.length_penalty,
                                                            num_beams=self.test_beam,
                                                            num_return_sequences=self.test_beam,
                                                            do_sample=False,
                                                            pad_token_id=self.processing_class.pad_token_id,
                                                            eos_token_id=self.processing_class.eos_token_id,)

    def get_hash(self, x):
            x = [str(_) for _ in x]
            return '-'.join(x)

    def prefix_allowed_tokens_fn(self, batch_id, input_ids):
            hash_number = self.get_hash(input_ids)
            if hash_number in self.hash_dict:
                return self.hash_dict[hash_number]
            return []
    
    def _set_signature_columns_if_needed(self):
        # 启用 self.args.remove_unused_columns 时，会移除签名之外的列。
        # 默认情况下，此方法将 self._signature_columns 设为模型所需的输入列。
        # GRPOTrainer 会预处理数据，因此不能直接使用模型的输入列。
        # 此处重写该方法，使用 training_step 所需的列。
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    # def _get_train_sampler(self,  *args, **kwargs) -> Sampler:
    #     # 返回在多个进程中重复每条提示词的采样器。
    #     # 将相同提示词分配到不同 GPU 后，可以在每个提示词分组内
    #     # 正确计算和归一化奖励。各进程使用同一随机种子，以保持提示词分配一致，
    #     # 避免分组出现差异。
    #     sampler = super()._get_train_sampler(*args, **kwargs)
    #     return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)
    
    def _get_train_sampler(self, train_dataset=None) -> Sampler:
        # 返回在多个进程中重复每条提示词的采样器。
        # 将相同提示词分配到不同 GPU 后，可以在每个提示词分组内
        # 正确计算和归一化奖励。各进程使用同一随机种子，以保持提示词分配一致，
        # 避免分组出现差异。
        if train_dataset is None:
            train_dataset = self.train_dataset
        return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # 返回在多个进程中重复每条提示词的采样器。
        # 将相同提示词分配到不同 GPU 后，可以在每个提示词分组内
        # 正确计算和归一化奖励。各进程使用同一随机种子，以保持提示词分配一致，
        # 避免分组出现差异。
        return RepeatRandomSampler(eval_dataset, self.num_generations, seed=self.args.seed)

    # 获取当前模型和参考模型下补全中每个词元的对数概率
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        # 序列最后一个位置的 logits 稍后会被移除，因此先将 logits_to_keep 加 1
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
        logits = logits[:, :-1, :]  # 形状为 (B, L-1, V)，去掉最后一组用于预测下一词元的 logits

        input_ids = input_ids[:, -logits_to_keep:]
        # Transformers 4.48 及更早版本不支持 logits_to_keep 参数，此处手动截取 logits。
        # 参见 https://github.com/huggingface/trl/issues/2770
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, input_ids)  # 计算输入词元的对数概率

    def _move_model_to_vllm(self):
        with unwrap_model_for_generation(
            self.model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
        ) as unwrapped_model:
            if is_compiled_module(unwrapped_model):
                unwrapped_model = unwrapped_model._orig_mod
            if is_peft_model(unwrapped_model):
                unwrapped_model.merge_adapter()
                state_dict = unwrapped_model.state_dict()
                unwrapped_model.unmerge_adapter()
                # 移除 base_model 和 base_layer 前缀
                state_dict = {
                    k.removeprefix("base_model.model.").replace(".base_layer", ""): v for k, v in state_dict.items()
                }
                # 移除键中含适配器前缀（如 "_lora"）的条目
                state_dict = {k: v for k, v in state_dict.items() if unwrapped_model.prefix not in k}
                # 对需保存的模块，移除其前缀并舍弃原始模块
                state_dict = {
                    k.replace("modules_to_save.default.", ""): v
                    for k, v in state_dict.items()
                    if "original_module" not in k
                }
            else:
                state_dict = unwrapped_model.state_dict()
        if self.accelerator.is_main_process:
            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            llm_model.load_weights(state_dict.items())
    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]

        if self.add_gt or self.test_during_training or self.dynamic_sampling:
            histories = [self.prompt2history[x["prompt"]] for x in inputs]
            targets = [self.history2target[x] for x in histories]
            # print(f"targets: {targets}")
            num_categories = len(set(targets)) 
        # target_ids = self.processing_class(targets, return_tensors="pt", padding=True, padding_side="left")["input_ids"]
        # target_ids = target_ids.to(device)
        
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        ccc = ConstrainedLogitsProcessor(
                # guidance_scale=1.0,
                # cf_logits=None,
                prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                # cf_dict=sasrec_dict,
                # unconditional_ids=None,
                num_beams=self.num_generations if self.beam_search else 1,
                base_model=self.base_model
            )
        self.logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), ccc])
        self.test_lp_list = LogitsProcessorList([ccc])

        # 使用 vLLM 或常规方式生成补全
        if self.args.use_vllm:
            # 必要时先由主进程加载权重
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # 使用 vLLM 生成补全，汇集所有提示词并在主进程中一次调用完成
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                outputs = self.llm.generate(all_prompts_text, sampling_params=self.sampling_params, use_tqdm=False)
                completion_ids = [out.token_ids for completions in outputs for out in completions.outputs]
            else:
                completion_ids = [None] * len(all_prompts_text)
            # 将主进程生成的补全广播到所有进程，
            # 每个进程再取属于自己的切片。
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts),
                (self.accelerator.process_index + 1) * len(prompts),
            )
            completion_ids = completion_ids[process_slice]

            # 对补全进行填充，然后与提示词拼接
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            # 常规生成流程
            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                topk = [3, 5, 10, 20]
                ndcg = [0 , 0, 0, 0]
                hr = [0, 0, 0, 0]

                if self.test_during_training:
                    dedup_prompt = []
                    dedup_mask = []
                    dedup_target = []

                    for i in range(len(prompt_ids)):
                        if i % self.num_generations == 0:
                            dedup_prompt.append(prompt_ids[i])
                            dedup_mask.append(prompt_mask[i])
                            dedup_target.append(targets[i])
                    
                    dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                    dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                    # print(f"dedup_prompt_ids: {dedup_prompt_ids.shape}")
                
                    # print(f"test_beam: {self.test_beam}")
                    with torch.no_grad():
                        test_completion_ids = unwrapped_model.generate(
                            dedup_prompt_ids, attention_mask=dedup_prompt_mask, generation_config=self.test_generation_config,
                            logits_processor=self.test_lp_list,
                        )
                    
                    # print(f"test_completion_ids: {test_completion_ids.shape}")
                    if self.base_model.lower().find("llama")>-1:
                        test_completions = self.processing_class.batch_decode(test_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    else:
                        test_completions = self.processing_class.batch_decode(test_completion_ids, skip_special_tokens=True)
                    test_completions = [_.split("Response:\n")[-1] for _ in test_completions]
                    test_comp_lis = [test_completions[i:i+self.test_beam] for i in range(0, len(test_completions), self.test_beam)]
                    for i, comp_lis in enumerate(test_comp_lis):
                        target = dedup_target[i]
                        for j in range(len(comp_lis)):
                            if comp_lis[j].strip("\n\"") == target.strip("\n\""):
                                for index, k in enumerate(topk):
                                    if j < k:
                                        hr[index] += 1
                                        ndcg[index] += 1 / math.log2(j+2) 
                                break
                    hr = [elm/len(dedup_target) for elm in hr]
                    ndcg = [elm/len(dedup_target) for elm in ndcg]

               

                if self.beam_search:
                    dedup_prompt = []
                    dedup_mask = []
                    for i in range(len(prompt_ids)):
                        if i % self.num_generations == 0:
                            dedup_prompt.append(prompt_ids[i])
                            dedup_mask.append(prompt_mask[i])
                    dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                    dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                    # print(f"dedup_prompt_ids: {dedup_prompt_ids.shape}")
                    prompt_completion_ids = unwrapped_model.generate(
                        dedup_prompt_ids, attention_mask=dedup_prompt_mask, generation_config=self.generation_config,
                        logits_processor=self.logits_processor,
                    )
                    # print(f"prompt_ids: {prompt_ids.shape}")
                    # print(f"prompt_completion_ids: {prompt_completion_ids.shape}")
                else:
                    if self.dynamic_sampling:
                        lis1 = []
                        lis2 = []
                        extended_targets = []
                        for i in range(0, len(prompt_ids), self.num_generations):
                            lis1.extend([prompt_ids[i]]*int(1.5*self.num_generations))
                            lis2.extend([prompt_mask[i]]*int(1.5*self.num_generations))
                            extended_targets.extend([targets[i]]*int(1.5*self.num_generations))
                        extended_prompt_ids = torch.stack(lis1).to(device)
                        extended_prompt_mask = torch.stack(lis2).to(device)
                        # print(f"extended_prompt_ids: {extended_prompt_ids.shape}")
                        # print(f"extended_prompt_mask: {extended_prompt_mask.shape}")
                        prompt_completion_ids = unwrapped_model.generate(
                            extended_prompt_ids, attention_mask=extended_prompt_mask, generation_config=self.generation_config,
                            logits_processor=self.logits_processor,
                        )
                        prompt_length = prompt_ids.size(1)
                        extended_completion_ids = prompt_completion_ids[:, prompt_length:]
                        if self.base_model.lower().find("llama")>-1:
                            extended_completions_text = self.processing_class.batch_decode(extended_completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        else:
                            extended_completions_text = self.processing_class.batch_decode(extended_completion_ids, skip_special_tokens=True)
                        # print(f"extended_completions_text: {extended_completions_text}")

                        def select_completion(completions, target):
                            from collections import Counter
                            selected = []
                            completion_times = Counter(completions)
                            completion_times = dict(sorted(completion_times.items(), key=lambda x: x[1], reverse=True))
                            if target in completions:
                                selected.extend([target]*min(completion_times[target], self.num_generations))
                            if len(selected) == self.num_generations:
                                return selected
                            for item in completion_times:
                                if item != target and completion_times[item] > 0:
                                    selected.append(item)
                                    completion_times[item] -= 1
                                    if len(selected) == self.num_generations:
                                        return selected
                            while len(selected) < self.num_generations:
                                for item in completion_times:
                                    if item != target and completion_times[item] > 0:
                                        selected.append(item)
                                        completion_times[item] -= 1
                                        if len(selected) == self.num_generations:
                                            return selected
                        selected_completion = []
                        for i in range(0, len(extended_completions_text), int(self.num_generations*1.5)):
                            selected_completion.extend(select_completion(extended_completions_text[i:i+int(self.num_generations*1.5)], extended_targets[i]))
                        # print(f"selected_completion: {len(selected_completion)}")
                        selected_completion_ids = self.processing_class(selected_completion, return_tensors="pt", padding=True, padding_side="right", \
                            add_special_tokens=True)["input_ids"].to(device)
                        # print(f"selected_completion_ids: {selected_completion_ids.shape}")
                        prompt_completion_ids = torch.cat([prompt_ids, selected_completion_ids], dim=1)
                        # print(f"dynSam_prompt_completion_ids: {prompt_completion_ids.shape}")
                            
                    else:
                        prompt_completion_ids = unwrapped_model.generate(
                            prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config,
                            logits_processor=self.logits_processor,
                        )

            if self.add_gt:
                repeat = len(prompts) // num_categories
                new_prompt_completions = []
                flag = False
                # rep_ind = [random.randint(i, i+repeat-1) for i in range(0, len(prompts), repeat)]
                for i in range(len(prompts)):
                    if (i+1)%repeat == 0:
                        target_ids = self.processing_class(targets[i], return_tensors="pt", padding=True, padding_side="left", \
                            add_special_tokens=True)["input_ids"].squeeze()
                        # print(f"target_ids: {target_ids.shape}")
                        # print(f"prompt_ids: {prompt_ids[idx].shape}")
                        target_ids = target_ids.to(device)
                        added_ids = torch.cat([prompt_ids[i], target_ids], dim=0)
                        # print(f"added_ids: {added_ids.shape}")
                        new_prompt_completions.append(added_ids)
                    else:
                        new_prompt_completions.append(prompt_completion_ids[i])
                prompt_completion_ids = pad(new_prompt_completions, padding_value=self.processing_class.pad_token_id)
                
                    
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            
            completion_ids = prompt_completion_ids[:, prompt_length:]


        # 掩蔽第一个 EOS 词元之后的所有位置
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        # completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print(completions_text)
        
        # 拼接 prompt_mask 和 completion_mask，以便计算 logits
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, P+C)

        logits_to_keep = completion_ids.size(1)  # 只需计算补全词元的 logits
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        # 解码生成的补全
        if self.base_model.lower().find("llama")>-1:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print(completions_text)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text
        
        div_lis = [len(set(completions_text[i:i+self.num_generations]))/self.num_generations for i in range(0, len(completions_text), self.num_generations)]
        # cate_diversity = len(set(completions_text))/len(completions_text)
        cate_diversity = sum(div_lis)/len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)        
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):  # 使用 nn.Module 以兼容编译后的模型
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # 形状为 (B*G,)
            else:
                # 重复 "prompt" 和 "completion" 以外的所有输入列，使其与生成次数匹配
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # 收集每个奖励函数的输出。补全可能分散在不同进程中，
        # 而归一化奖励时需要同一组的所有结果。
        rewards_per_func = gather(rewards_per_func)

        # 对各奖励函数的输出加权求和
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        # 计算每组奖励的统计量
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

        # 对奖励进行归一化以计算优势值
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        # print(f"advantages: {advantages}")

        # 对数据切片，仅保留当前进程所需的部分
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]



        # 记录指标
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):  # 使用 nn.Module 以兼容编译后的模型
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())


        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)

        if self.test_during_training:
            for i in range(len(topk)):
                self._metrics[f"NDCG@{topk[i]}"].append(ndcg[i])
                self._metrics[f"HR@{topk[i]}"].append(hr[i])

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd

            # 用于记录日志
            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)

            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }
    

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")


        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # 只需计算补全词元的 logits

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1

        advantages = inputs["advantages"]

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)

        if self.dapo:
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()
        elif self.gspo:
            per_token_ratio = per_token_logps - per_token_logps.detach()
            s_score = torch.exp((per_token_ratio*completion_mask).sum(dim=1)/completion_mask.sum(dim=1)) 
            sequence_kl = (per_token_kl * completion_mask).sum(dim=1)/completion_mask.sum(dim=1)
            loss = -(s_score*advantages - self.beta*sequence_kl).mean()
        else:
            loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        # 记录指标

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)
        
        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
                
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # 计算各指标的平均值

        # 训练和评估都可能调用此方法。评估时 logs 的键带有 "eval_" 前缀，
        # 因此给 metrics 的键也加上 "eval_"，保持格式一致。
        if next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # Transformers 4.46 及更早版本
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        使用 Trainer 中的信息生成模型卡草稿。

        Args:
            model_name (`str` 或 `None`，可选，默认值为 `None`):
                模型名称。
            dataset_name (`str` 或 `None`，可选，默认值为 `None`):
                训练数据集的名称。
            tags (`str`、`list[str]` 或 `None`，可选，默认值为 `None`):
                模型卡的标签。
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))

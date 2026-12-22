from enum import Enum
from typing import TYPE_CHECKING, Any, List, Literal, Optional

from loguru import logger
from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    pass


class StrEnum(str, Enum):
    """
    Pydantic-friendly string enum base class
    Supports direct string comparison, e.g.: `if platform == PlatformType.CHAT`
    Also supports string literal comparison, e.g.: `if platform == "chat"`
    """

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value):
        for member in cls:
            if member.value == value:
                return member
        return None


class BaseConfigModel(BaseModel):
    """Base configuration model with default extra='allow'"""

    model_config = {"extra": "allow"}


class PlatformType(StrEnum):
    """Data source platform"""

    CHAT = "chat"
    TELEGRAM = "telegram"


class LanguageType(StrEnum):
    """Data language"""

    ZH = "zh"
    EN = "en"


class DataModality(StrEnum):
    """Data modality"""

    TEXT = "text"
    IMAGE = "image"
    STICKER = "sticker"
    # AUDIO = "audio"
    # VIDEO = "video"


class CombineStrategy(StrEnum):
    """Combination strategy"""

    TIME_WINDOW = "time_window"


class CleanStrategy(StrEnum):
    """Data cleaning strategy"""

    LLM = "llm"


class FinetuningType(StrEnum):
    """Finetuning type"""

    LORA = "lora"
    # FULL = "full"
    # FREEZE = "freeze"


class CommonArgs(BaseConfigModel):
    """NOTE that all parameters here will be parsed by `HfArgumentParser`. Non-HfArgumentParser parameters should be placed in make_dataset_args."""

    model_name_or_path: str = Field(...)
    adapter_name_or_path: Optional[str] = Field(None, description="Also as output_dir of train_sft_args")
    template: str = Field(..., description="model template")
    default_system: str = Field(..., description="default system prompt")
    finetuning_type: FinetuningType = Field(FinetuningType.LORA)
    media_dir: str = Field("dataset/media")
    image_max_pixels: int = Field(409920, description="used in llama-factory, 409920 represents 720P")
    enable_thinking: bool = Field(False, description="used in llama-factory")
    trust_remote_code: bool = Field(True, description="used in huggingface")


class CliArgs(BaseModel):
    model_config = {"extra": "forbid"}
    full_log: bool = Field(False)
    log_level: str = Field("INFO", description="DEBUG, INFO, WARNING, ERROR, CRITICAL")


class CodexExecArgs(BaseConfigModel):
    model: Optional[str] = None
    effort: Optional[str] = None
    batch_size: Optional[int] = None
    max_tokens: Optional[int] = None
    timeout: Optional[int] = None
    command: Optional[str] = None
    sandbox: Optional[str] = None
    request_interval_seconds: float = Field(1.0, ge=0)
    capacity_cooldown_seconds: float = Field(10.0, ge=0)


class AgentDistillArgs(BaseConfigModel):
    llm_provider: str = Field("codex_exec", description="LLM backend for agent distill: codex_exec or api")
    # The request settings below apply to the api backend. codex_exec reads them from codex_exec_args.
    batch_size: int = Field(10, ge=1, description="Maximum concurrent distillation requests")
    max_tokens: Optional[int] = Field(
        None, ge=1, description="Maximum output tokens per distillation request"
    )
    timeout: int = Field(120, ge=1, description="Timeout in seconds for distillation requests")
    context_window: Optional[int] = Field(None, ge=1, description="Context window of the API model")
    reasoning_effort: Optional[str] = Field(
        None, description="Sent as reasoning_effort; values depend on the provider"
    )
    extra_body: Optional[dict[str, Any]] = Field(None, description="Merged into every API request body")
    structured_output: Optional[Literal["json_schema", "json_object"]] = Field(
        None, description="Response format for requests with a schema; unset tries json_schema first"
    )


class LLMCleanConfig(BaseConfigModel):
    accept_score: int = Field(
        2,
        description="Acceptable LLM scoring threshold: 1 (worst) to 5 (best). Data scoring below this threshold will not be used for training.",
    )
    enable_thinking: bool = Field(False, description="used in llama-factory")


class CleanDatasetConfig(BaseConfigModel):
    enable_clean: bool = False
    clean_strategy: CleanStrategy = CleanStrategy.LLM
    llm: LLMCleanConfig = LLMCleanConfig(accept_score=2, enable_thinking=False)


class VisionApiConfig(BaseConfigModel):
    """Vision API specific configuration"""

    enable: bool = Field(default=False, description="Whether to enable Vision API for image recognition")
    api_key: Optional[str] = None
    api_url: Optional[str] = None
    model_name: Optional[str] = None
    max_workers: Optional[int] = None


class TelegramArgs(BaseModel):
    model_config = {"extra": "forbid"}
    my_id: str = Field(default="user1234567890", description="Your own telegram id")


class MakeDatasetArgs(BaseConfigModel):
    csv_folder: str = "./dataset/csv"
    model_config = {"extra": "forbid"}

    platform: PlatformType = Field(..., description="Data source platform")
    telegram_args: Optional[TelegramArgs] = None
    language: LanguageType = Field(LanguageType.ZH, description="Common language used in chat")
    include_type: List[DataModality] = Field([DataModality.TEXT], description="Types of data to include")
    max_image_num: int = Field(2, description="Maximum number of images per single data entry")
    blocked_words: List[str] = Field([], description="List of blocked words")
    add_time: bool = Field(False, description="Whether to add time to the dataset")
    add_relation: bool = Field(False, description="Whether to add chat relation to the dataset")
    single_combine_strategy: CombineStrategy = Field(
        CombineStrategy.TIME_WINDOW,
        description="Strategy for combining single person's messages into a single sentence",
    )
    qa_match_strategy: CombineStrategy = Field(
        CombineStrategy.TIME_WINDOW, description="Strategy for forming QA pairs"
    )
    single_combine_time_window: int = Field(
        2, description="Time window for combining single person's messages (minutes)"
    )
    qa_match_time_window: int = Field(5, description="Time window for forming QA pairs (minutes)")
    combine_msg_max_length: int = Field(2048, description="Maximum length of combined messages")
    messages_max_length: int = Field(
        2048, description="Maximum character count for messages, used with cutoff_len"
    )
    prompt_with_history: bool = Field(
        False, description="Whether to include conversation history in prompt, invalid for multimodal data"
    )
    clean_dataset: CleanDatasetConfig = Field(CleanDatasetConfig(), description="Data cleaning configuration")
    online_llm_clear: bool = Field(False)
    base_url: Optional[str] = Field(None, description="Base URL for online LLM")
    llm_api_key: Optional[str] = Field(None, description="API key for online LLM")
    model_name: Optional[str] = Field(
        None, description="Model name for online LLM, recommend using larger parameter models"
    )
    clean_batch_size: int = Field(10, description="Batch size for data cleaning")
    vision_api: VisionApiConfig = Field(VisionApiConfig())


class QuantizationArgs(BaseConfigModel):
    """Quantization arguments aligned with LLaMA-Factory QuantizationArguments.

    These parameters are passed directly to LLaMA-Factory's HfArgumentParser
    for both training and inference. LLaMA-Factory internally maps
    ``quantization_bit`` to ``BitsAndBytesConfig(load_in_4bit/load_in_8bit)``,
    so there is no need to expose ``load_in_4bit`` / ``load_in_8bit`` directly.

    Reference: LLaMA-Factory src/llamafactory/hparams/model_args.py QuantizationArguments
    """

    quantization_method: Optional[str] = Field(
        None,
        description="Quantization method: bnb, gptq, awq, aqlm, quanto, eetq, hqq, mxfp4, fp8",
    )
    quantization_bit: Optional[int] = Field(
        None,
        description="Number of bits for on-the-fly quantization (e.g. 4 or 8)",
    )
    quantization_type: Optional[Literal["nf4", "fp4"]] = Field(
        None,
        description="Quantization data type for bitsandbytes int4 training: nf4 or fp4",
    )
    double_quantization: Optional[bool] = Field(
        None,
        description="Whether to use double quantization in bitsandbytes int4 training",
    )

    def get_non_none_dict(self) -> dict:
        """Return only the non-None fields as a dict, for merging into other configs."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class TrainSftArgs(BaseConfigModel):
    stage: str = Field("sft", description="Training stage")
    dataset: str = Field(..., description="Dataset name")
    dataset_dir: str = Field("./dataset/res_csv/sft", description="Dataset directory")
    resume_adapter_name_or_path: Optional[str] = Field(
        None,
        description="Existing LoRA adapter path to continue SFT from. Output still uses common_args.adapter_name_or_path.",
    )
    freeze_multi_modal_projector: bool = Field(
        False, description="Whether to freeze multimodal projector during MLLM training"
    )
    use_fast_tokenizer: bool = Field(True, description="Whether to use fast tokenizer")
    lora_target: str = Field(..., description="LoRA target modules")
    lora_rank: int = Field(4, description="LoRA rank")
    lora_dropout: float = Field(0.25, description="LoRA dropout")
    weight_decay: float = Field(0.1, description="Weight decay")
    overwrite_cache: bool = Field(True, description="Whether to overwrite cache")
    per_device_train_batch_size: int = Field(4, description="Training batch size per device")
    gradient_accumulation_steps: int = Field(8, description="Gradient accumulation steps")
    lr_scheduler_type: str = Field("cosine", description="Learning rate scheduler type")
    cutoff_len: int = Field(4096, description="Cutoff length")
    logging_steps: int = Field(10, description="Logging steps")
    save_steps: int = Field(100, description="Model save steps")
    learning_rate: float = Field(1e-4, description="Learning rate")
    warmup_ratio: float = Field(0.1, description="Warmup ratio")
    num_train_epochs: int = Field(2, description="Number of training epochs")
    plot_loss: bool = Field(True, description="Whether to plot loss curve")
    fp16: bool = Field(True, description="Whether to use fp16")
    flash_attn: str = Field("fa2", description="Flash Attention type")
    quantization: QuantizationArgs = Field(
        default_factory=QuantizationArgs,
        description="Quantization settings for on-the-fly quantization (QLoRA, etc.)",
    )
    preprocessing_num_workers: int = Field(16, description="Number of preprocessing worker processes")
    dataloader_num_workers: int = Field(4, description="Number of dataloader worker processes")
    deepspeed: Optional[str] = Field(
        None, description="DeepSpeed configuration file path for multi-GPU training"
    )
    do_train: bool = Field(True)


class TrainPtArgs(TrainSftArgs):
    stage: str = Field("pt", description="Pre-training stage")
    dataset: str = Field(..., description="Pre-training dataset name")
    output_dir: Optional[str] = Field(None, description="PT output directory")
    packing: Optional[bool] = Field(
        None,
        description="Whether to pack sequences. LlamaFactory enables packing automatically for stage=pt.",
    )


class InferArgs(BaseConfigModel):
    repetition_penalty: float = Field(1.2, description="Repetition penalty")
    temperature: float = Field(..., description="Temperature")
    top_p: float = Field(..., description="Top-p sampling")
    max_length: int = Field(..., description="Maximum generation length")


class EmbeddingServiceArgs(BaseConfigModel):
    model_name_or_path: str = Field(
        "./models/Qwen3-Embedding-4B",
        description="Default local embedding model path or Hugging Face model id",
    )
    device: str = Field("cuda:0", description="Device used by the local embedding service")
    host: str = Field("127.0.0.1", description="Local embedding service host")
    port: int = Field(8097, description="Local embedding service port")
    max_length: int = Field(4096, description="Maximum token length for embedding inputs")
    min_retry_max_length: int = Field(
        512,
        description="Minimum token length when retrying after CUDA OOM",
    )
    request_timeout: float = Field(120.0, description="HTTP client timeout for embedding requests")


class VllmArgs(BaseConfigModel):
    gpu_memory_utilization: float = Field(default=0.9, description="vllm GPU memory utilization")
    dtype: Optional[Literal["auto", "float16", "bfloat16", "float32", "half", "bf16"]] = Field(
        default=None,
        description=(
            "Data type for vLLM inference. Use 'float16' (or its alias 'half') for GPUs with "
            "compute capability < 8.0 (e.g. Tesla T4, V100) that do not support bfloat16. "
            "Allowed values: 'auto', 'float16', 'bfloat16', 'float32', 'half', 'bf16'."
        ),
    )
    quantization: Optional[str] = Field(
        default=None, description="Quantization method for vLLM, e.g. 'awq', 'gptq'"
    )
    load_format: Optional[str] = Field(
        default=None, description="Format for loading weights, e.g. 'awq', 'gptq'"
    )


class TestModelArgs(BaseConfigModel):
    test_data_path: str = Field(default="dataset/eval/test_data-en.json", description="Test data path")


class CommonMethods:
    def _parse_dataset_name(self) -> str:
        """Parse and process dataset name"""
        if hasattr(self, "include_type") and "image" in getattr(self, "include_type", []):
            return getattr(self, "dataset", "") + "-vl"
        return getattr(self, "dataset", "")


class SecurityArgs(BaseModel):
    model_config = {"extra": "forbid"}

    storage_mode: Literal["encrypted", "plaintext"] = "plaintext"
    state_dir: str = ".weclone"
    runtime_dir: str | None = None


class HarnessInteractionArgs(BaseModel):
    """When and how the clone answers. `strategy` is for channels that chose none; /api/v1/chat always answers at
    once."""

    model_config = {"extra": "forbid"}

    strategy: Literal["immediate", "im"] = "im"
    latency: Literal["natural", "fast"] = Field(
        "natural", description="fast draws no delay; the quiet time still applies"
    )
    wait_seconds: float = Field(8.0, ge=0, description="Quiet time after the other side's last message")
    max_regenerations: int = Field(3, ge=0)
    hourly_runs_factor: float = Field(
        1.5, gt=0, description="A contact's runs per hour are capped at the owner's own most, times this"
    )
    dream_hour_share: float = Field(
        0.005, ge=0, le=1, description="Hours below this share of the owner's messages are the clone's night"
    )
    proactive: bool = False


class HarnessPromptArgs(BaseModel):
    """Character budgets of the prompt's blocks, and what goes into them."""

    model_config = {"extra": "forbid"}

    rules_chars: int = Field(900, ge=0)
    style_chars: int = Field(600, ge=0)
    owner_rules_chars: int = Field(400, ge=0)
    identity_chars: int = Field(500, ge=0)
    contact_chars: int = Field(1700, ge=0)
    examples_chars: int = Field(900, ge=0)
    history_chars: int = Field(8000, ge=0)
    turn_chars: int = Field(1800, ge=0)
    total_chars: int = Field(14800, ge=0)
    history_before_min_chars: int = Field(1000, ge=0)
    history_before_max_chars: int = Field(4000, ge=0)
    examples: int = Field(3, ge=0)
    example_max_chars: int = Field(300, ge=0)
    identity_min_support: int = Field(3, ge=1)
    identity_facts: int = Field(10, ge=0)
    rare_share: float = Field(
        0.05, ge=0, le=1, description="Style items used at most this often read 'hardly ever'"
    )
    always_share: float = Field(
        0.9, ge=0, le=1, description="Style items used at least this often read 'nearly always'"
    )
    frequency_control: bool = True


class HarnessToolsArgs(BaseModel):
    model_config = {"extra": "forbid"}

    max_rounds: int = Field(2, ge=0)
    recall_profile_facts: int = Field(8, ge=0)
    recall_other: int = Field(4, ge=0)
    search_chat_episodes: int = Field(2, ge=0)
    candidate_profile_facts: int = Field(30, ge=0)
    candidate_other: int = Field(20, ge=0)
    candidate_episodes: int = Field(5, ge=0)


class HarnessMemoryArgs(BaseModel):
    model_config = {"extra": "forbid"}

    online_extraction: bool = True


class HarnessCodexArgs(BaseModel):
    """The reply model of the codex backend, run on the owner's Codex subscription. The command is
    codex_exec_args.command."""

    model_config = {"extra": "forbid"}

    model: Optional[str] = Field(None, description="Codex's own default when empty")
    effort: str = "low"
    turn_timeout_seconds: float = Field(
        120, gt=0, description="Longest a reply may take, tool calls included"
    )


class HarnessArgs(BaseModel):
    """The clone runtime that `weclone-cli server --harness` serves."""

    model_config = {"extra": "forbid"}

    data_dir: str = Field("dataset/harness", description="Business database and imported profiles")
    backend: Literal["api", "codex"] = Field(
        "api", description="The reply model: the api model service, or the owner's Codex subscription"
    )
    codex: HarnessCodexArgs = Field(default_factory=HarnessCodexArgs)
    timezone: Optional[str] = Field(
        None, description="The owner's time zone, such as Asia/Shanghai; local by default"
    )
    interaction: HarnessInteractionArgs = Field(default_factory=HarnessInteractionArgs)
    prompt: HarnessPromptArgs = Field(default_factory=HarnessPromptArgs)
    tools: HarnessToolsArgs = Field(default_factory=HarnessToolsArgs)
    memory: HarnessMemoryArgs = Field(default_factory=HarnessMemoryArgs)
    plugins: dict[str, dict] = Field(
        default_factory=dict, description="The plugins turned on, by name, each with its own settings"
    )


class WcConfig(BaseModel):
    model_config = {"extra": "forbid"}

    version: str = Field(..., description="Configuration file version")
    common_args: CommonArgs = Field(..., description="Common parameters")
    cli_args: CliArgs = Field(..., description="Command line arguments")
    security_args: SecurityArgs = Field(default_factory=SecurityArgs)
    codex_exec_args: Optional[CodexExecArgs] = None
    agent_distill_args: Optional[AgentDistillArgs] = None
    harness_args: HarnessArgs = Field(default_factory=HarnessArgs)
    make_dataset_args: MakeDatasetArgs = Field(..., description="Dataset processing parameters")
    train_sft_args: TrainSftArgs = Field(..., description="SFT fine-tuning parameters")
    train_pt_args: Optional[TrainPtArgs] = Field(None, description="PT continued pre-training parameters")
    infer_args: InferArgs = Field(..., description="Inference parameters")
    embedding_service_args: EmbeddingServiceArgs = Field(default_factory=EmbeddingServiceArgs)
    vllm_args: VllmArgs = Field(VllmArgs())
    test_model_args: TestModelArgs = Field(TestModelArgs())


class WCInferConfig(CommonArgs, InferArgs):
    """Final configuration model for Web Demo / API Service (based on LLaMA-Factory ChatModel)"""

    pass


class WCTrainSftConfig(CommonArgs, TrainSftArgs, CommonMethods):
    """Final configuration model for SFT training"""

    # Training output directory, converted from adapter_name_or_path
    output_dir: Optional[str] = Field(None)
    dataset: str = Field(..., description="Dataset name")

    @model_validator(mode="after")
    def process_config(self):
        output_adapter_value = getattr(self, "adapter_name_or_path", None)
        resume_adapter_value = getattr(self, "resume_adapter_name_or_path", None)

        if output_adapter_value:
            self.output_dir = output_adapter_value

        if resume_adapter_value:
            self.adapter_name_or_path = resume_adapter_value
        elif hasattr(self, "adapter_name_or_path"):
            delattr(self, "adapter_name_or_path")

        self.dataset = self._parse_dataset_name()
        if hasattr(self, "resume_adapter_name_or_path"):
            delattr(self, "resume_adapter_name_or_path")
        if hasattr(self, "quantization"):
            delattr(self, "quantization")
        if hasattr(self, "include_type"):
            delattr(self, "include_type")

        return self


class WCTrainPtConfig(CommonArgs, TrainPtArgs):
    """Final configuration model for continued pre-training"""

    output_dir: Optional[str] = Field(None)

    @model_validator(mode="after")
    def process_config(self):
        adapter_name_value = getattr(self, "adapter_name_or_path", None)

        if self.output_dir is None and adapter_name_value:
            self.output_dir = adapter_name_value

        if hasattr(self, "adapter_name_or_path"):
            delattr(self, "adapter_name_or_path")
        if hasattr(self, "quantization"):
            delattr(self, "quantization")

        return self


class WCMakeDatasetConfig(CommonArgs, MakeDatasetArgs, CommonMethods):
    """Final configuration model for creating datasets"""

    model_config = {"extra": "allow"}  # Explicitly set to allow

    dataset: str = Field(..., description="Dataset name")
    dataset_dir: str = Field("./dataset/res_csv/sft", description="Dataset directory")
    cutoff_len: int = Field(4096, description="Cutoff length")

    @model_validator(mode="after")
    def process_config(self):
        # Validate Telegram configuration
        if self.platform == PlatformType.TELEGRAM:
            if self.telegram_args is None or self.telegram_args.my_id == "user1234567890":
                logger.error(
                    "When using the Telegram platform, please set a valid `telegram_args.my_id`. The `from_id` in `result.json` for the messages you send represents your user ID."
                )
                exit(1)

        self.dataset = self._parse_dataset_name()

        return self

# این فایل برای اجرای نسخه نهایی برنامه است و در آن مرحله آموزش مدل انجام نمی‌شود

import os
from pathlib import Path

import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageTk, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

# مسیر پایه پروژه؛ یعنی همان پوشه‌ای که app.py داخل آن قرار دارد
BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR / "models"

# تنظیمات اصلی پروژه
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 160
IN_CHANNELS = 3
CLASS_NAMES_REF = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_NAMES = CLASS_NAMES_REF
NUM_CLASSES = len(CLASS_NAMES)
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]

# مسیر checkpointها؛ این سه فایل باید داخل پوشه models کنار app.py باشند
SIMPLE_CKPT = SAVE_DIR / "simple_cnn_checkpoint.pth"
DEEPER_CKPT = SAVE_DIR / "best_deeper_cnn_checkpoint.pth"
RESNET_CKPT = SAVE_DIR / "resnet18_stage2_best.pth"


def neu_preprocess_pil(img: Image.Image) -> Image.Image:
    """Preprocess مخصوص CNNها: grayscale + autocontrast + RGB."""
    grayscale_image = img.convert("L")
    contrasted_image = ImageOps.autocontrast(grayscale_image, cutoff=1)
    return contrasted_image.convert("RGB")


def to_rgb_image(img: Image.Image) -> Image.Image:
    """Preprocess مخصوص ResNet: فقط تبدیل به RGB."""
    return img.convert("RGB")


_to_rgb = transforms.Lambda(to_rgb_image)

class ConvBlock(nn.Module):
    """
    in_channels  : تعداد کانال های ورودی
    out_channels : تعداد کانال هایی که بعد از convolution ساخته می شوند
    pool         : اگر True باشد بعد از convolution اندازه feature map نصف می شود

    این کلاس یک بلوک ساده و تکراری برای CNN می سازد.
    چون در SimpleCNN چند بار قرار است همین ترکیب Conv + BatchNorm + ReLU + Pooling
    تکرار شود، بهتر است آن را یک بار به شکل تمیز تعریف کنیم.
    """

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        # اول سازنده کلاس پدر را فراخوانی می‌کنیم
        # چون این کلاس از nn.Module ارث بری کرده و باید ساختار داخلی PyTorch درست مقداردهی گردد
        super().__init__()

        # لایه‌های داخل بلوک را ابتدا داخل یک لیست قرار می‌دهیم
        # به این صورت اگر pooling نیاز بود، بعداً به‌سادگی به انتهای همین لیست اضافه می‌شود
        block_layers = [
            # این لایه convolution ویژگی‌های محلی تصویر را استخراج می‌کند
            # kernel_size=3 یعنی هر فیلتر یک پنجره 3 در 3 از تصویر را بررسی می‌کند
            # padding=1 باعث می‌شود بعد از convolution اندازه تصویر تغییر نکند
            # bias=False گذاشته شده چون پس از آن BatchNorm داریم و bias جداگانه خیلی ضروری نیست
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            # BatchNorm مقدار خروجی کانال‌ها را پایدارتر می‌کند
            # این کار کمک می‌کند آموزش شبکه راحت‌تر و منظم‌تر پیش برود
            nn.BatchNorm2d(out_channels),

            # ReLU غیرخطی بودن را به مدل اضافه می‌کند
            # inplace=True یعنی برای کاهش مصرف حافظه، مقدار قبلی تا حد امکان در همان محل تغییر کند
            nn.ReLU(inplace=True),
        ]

        # اگر pool فعال باشد، بعد از استخراج ویژگی اندازه feature map را نصف می‌کنیم
        # این کار هم حجم محاسبات را کمتر می‌کند
        # هم باعث می‌شود مدل به‌تدریج به ویژگی‌های کلی‌تر تصویر برسد
        if pool:
            block_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        # در این مرحله همه لایه‌هایی که بالا ساختیم را به صورت یک مسیر متوالی قرار می‌دهیم
        # از این به بعد وقتی self.block فراخوانی شود، ورودی از همه این لایه‌ها عبور می‌کند
        self.block = nn.Sequential(*block_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ورودی از بلوک کانولوشنی عبور می‌کند
        # خروجی این تابع همان feature map جدید بعد از convolution و عملیات بعدی است
        return self.block(x)


class SimpleCNN(nn.Module):
    """
    این مدل به عنوان baseline پروژه استفاده می شود.

    SimpleCNN عمدا ساده تر از DeeperCNN است.
    هدفش این نیست که بهترین مدل پروژه باشد،
    بلکه می خواهیم یک نقطه مقایسه واقعی داشته باشیم
    تا بعدا ببینیم مدل عمیق تر واقعا بهتر عمل کرده یا نه.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 6, img_size: int = 128):
        # سازنده کلاس پدر را فراخوانی می‌کنیم تا مدل به شکل درست در PyTorch ثبت شود
        super().__init__()

        # بخش استخراج ویژگی مدل را می‌سازیم
        # این بخش شامل سه بلوک کانولوشنی است
        # هر بلوک تعداد کانال‌ها را بیشتر و اندازه مکانی تصویر را کمتر می‌کند
        self.features = nn.Sequential(
            # در بلوک اول از تصویر خام ویژگی‌های ساده مثل لبه و تغییر روشنایی استخراج می‌شود
            ConvBlock(in_channels, 32, pool=True),

            # در بلوک دوم تعداد کانال‌ها بیشتر می‌شود
            # یعنی مدل می‌تواند الگوهای متنوع‌تری از سطح فولاد را حفظ کند
            ConvBlock(32, 64, pool=True),

            # در بلوک سوم ویژگی ها عمیق‌تر می‌شوند
            # این قسمت بیشتر روی ترکیب‌های پیچیده‌تر بافت و عیب تمرکز می‌کند
            ConvBlock(64, 128, pool=True),
        )

        # چون بعد از چند بار pooling اندازه خروجی دقیق feature extractor به img_size وابسته است
        # با یک تصویر ساختگی از مدل عبور می‌دهیم تا اندازه flatten شده را خودمان به صورت دستی محاسبه نکنیم
        flat = self._flat_size(in_channels, img_size)

        # بخش classifier ویژگی‌های استخراج شده را به کلاس نهایی تبدیل می‌کند
        # یعنی بعد از اینکه CNN ویژگی ها را ساخت، این قسمت تصمیم می‌گیرد تصویر مربوط به کدام عیب است
        self.classifier = nn.Sequential(
            # Dropout کمک می‌کند مدل بیش از حد به چند ویژگی خاص وابسته نشود
            # این برای کم کردن overfitting مفید است
            nn.Dropout(0.5),

            # ویژگی‌های flatten شده وارد لایه fully connected می‌شوند
            # این لایه ترکیب کلی ویژگی‌های استخراج شده را یاد می‌گیرد
            nn.Linear(flat, 512),

            # ReLU دوباره غیرخطی بودن را اضافه می‌کند
            nn.ReLU(inplace=True),

            # Dropout دوم کمی ملایم تر است
            # اینجا مدل به خروجی نزدیک‌تر شده و فقط کمی regularization اضافه می‌کنیم
            nn.Dropout(0.3),

            # لایه آخر به تعداد کلاس‌ها خروجی می‌دهد
            # هر خروجی یک logit برای یکی از انواع عیب فولاد است
            nn.Linear(512, num_classes),
        )

    def _flat_size(self, in_channels: int, img_size: int) -> int:
        """
        این تابع اندازه خروجی feature extractor را بعد از flatten شدن حساب می کند.

        به جای اینکه دستی حساب کنیم بعد از هر pooling اندازه تصویر چند می شود،
        یک tensor ساختگی از مدل رد می کنیم.
        این روش امن تر است، چون اگر بعدا معماری کمی تغییر کند
        اندازه ورودی classifier هم خودکار درست حساب می شود.
        """

        # چون فقط می‌خواهیم اندازه را حساب کنیم و قرار نیست آموزش انجام شود
        # محاسبه گرادیان را خاموش می‌کنیم تا حافظه اضافه مصرف نشود
        with torch.no_grad():
            # یک تصویر ساختگی با همان تعداد کانال و اندازه تصویر واقعی می‌سازیم
            dummy = torch.zeros(1, in_channels, img_size, img_size)

            # تصویر ساختگی را از بخش feature extractor رد می‌کنیم
            # numel تعداد کل مقادیر خروجی را می‌دهد
            return self.features(dummy).numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # تصویر ورودی اول وارد بخش استخراج ویژگی می‌شود
        x = self.features(x)

        # خروجی convolution هنوز چندبعدی است
        # برای ورود به لایه fully connected باید آن را به بردار تبدیل کنیم
        x = x.view(x.size(0), -1)

        # بردار ویژگی وارد classifier می‌شود و خروجی نهایی کلاس‌ها تولید می‌شود
        return self.classifier(x)


class SEBlock(nn.Module):
    """
    این بلوک همان Squeeze-and-Excitation است.

    ایده اش این است که همه کانال های feature map به یک اندازه مهم نیستند.
    بعضی کانال ها ممکن است ویژگی های مهم تری از عیب فولاد را گرفته باشند.
    این بلوک برای هر کانال یک وزن می سازد و کانال های مهم تر را تقویت می کند.
    """

    def __init__(self, channels: int, reduction: int = 16):
        # سازنده کلاس پدر را فراخوانی می‌کنیم
        super().__init__()

        # تعداد نورون های لایه مخفی را حساب می‌کنیم
        # channels // reduction باعث می‌شود شبکه توجه خیلی سنگین نشود
        # max هم برای این است که اگر تعداد کانال کم بود، لایه مخفی بیش از حد کوچک نشود
        hidden_channels = max(channels // reduction, 8)

        # این pooling از هر کانال فقط یک عدد خلاصه می‌سازد
        # یعنی اطلاعات مکانی فشرده می‌شود و فقط اهمیت کلی هر کانال باقی می‌ماند
        self.global_average_pool = nn.AdaptiveAvgPool2d(1)

        # این شبکه کوچک وزن هر کانال را تولید می‌کند
        # خروجی Sigmoid بین 0 و 1 است
        # یعنی هر کانال یا اثر کمتری می‌گذارد یا بیشتر حفظ می‌شود
        self.channel_gate = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # شکل ورودی را نگه می‌داریم
        # batch_size تعداد تصاویر batch است و channels تعداد کانال‌های feature map
        batch_size, channels, _, _ = x.shape

        # برای هر کانال یک مقدار میانگین می‌گیریم
        # خروجی از حالت چهار بعدی به شکل batch_size در channels تبدیل می‌شود
        pooled_features = self.global_average_pool(x).view(batch_size, channels)

        # از روی این خلاصه کانالی، وزن اهمیت هر کانال ساخته می‌شود
        # بعد دوباره آن را به شکل چهار بعدی درمی‌آوریم تا بتوانیم در feature map ضرب کنیم
        channel_weights = self.channel_gate(pooled_features).view(batch_size, channels, 1, 1)

        # هر کانال feature map در وزن خود ضرب می‌شود
        # کانال‌های مهم تر بیشتر حفظ می‌شوند و کانال‌های کم‌اهمیت‌تر ضعیف تر می‌شوند
        return x * channel_weights


class DoubleConvBlock(nn.Module):
    """
    این بلوک برای DeeperCNN استفاده می شود.

    داخلش دو convolution پشت سر هم داریم.
    این باعث می شود مدل قبل از کوچک کردن اندازه feature map،
    فرصت بیشتری برای استخراج ویژگی از همان سطح تصویر داشته باشد.
    """

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True, use_se: bool = True):
        # سازنده کلاس پدر را فراخوانی می‌کنیم
        super().__init__()

        # اگر downsample فعال باشد، convolution دوم با stride=2 اجرا می‌شود
        # یعنی اندازه مکانی feature map نصف می‌شود
        # اگر فعال نباشد، اندازه feature map ثابت باقی می‌ماند
        stride = 2 if downsample else 1

        # مسیر اصلی convolution را می‌سازیم
        # دو بار Conv-BN-ReLU متوالی استفاده شده است
        # تا مدل بتواند ویژگی‌های پیچیده تری نسبت به یک convolution تنها یاد بگیرد
        self.convolution_block = nn.Sequential(
            # convolution اول تعداد کانال‌ها را به out_channels تبدیل می‌کند
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),

            # BatchNorm خروجی convolution اول را پایدارتر می‌کند
            nn.BatchNorm2d(out_channels),

            # ReLU غیرخطی بودن را اضافه می‌کند
            nn.ReLU(inplace=True),

            # convolution دوم دوباره روی ویژگی ها کار می‌کند
            # اگر stride برابر 2 باشد، همین جا downsampling هم انجام می‌شود
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False),

            # BatchNorm بعد از convolution دوم هم استفاده می‌شود
            nn.BatchNorm2d(out_channels),

            # خروجی نهایی بلوک convolution با ReLU فعال می‌شود
            nn.ReLU(inplace=True),
        )

        # اگر use_se فعال باشد، بعد از convolution از attention کانالی استفاده می‌کنیم
        # اگر فعال نباشد، nn.Identity یعنی خروجی بدون تغییر رد شود
        self.channel_attention = SEBlock(out_channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # اول ورودی از دو convolution متوالی عبور می‌کند
        features = self.convolution_block(x)

        # بعد attention کانالی روی ویژگی ها اعمال می‌شود
        # این کمک می‌کند کانال‌های مهم تر برای تصمیم نهایی پررنگ‌تر شوند
        return self.channel_attention(features)


class AdaptiveConcatPool2d(nn.Module):
    """
    این pooling دو نوع خلاصه گیری را کنار هم استفاده می کند.

    Average pooling میانگین کلی ویژگی ها را نگه می دارد.
    Max pooling قوی ترین نشانه های موضعی را نگه می دارد.
    کنار هم گذاشتن این دو کمک می کند هم اطلاعات کلی بافت را داشته باشیم
    و هم نشانه های تیز و واضح عیب از بین نروند.
    """

    def __init__(self, output_size=(4, 4)):
        # سازنده کلاس پدر را فراخوانی می‌کنیم
        super().__init__()

        # این pooling از هر کانال میانگین مکانی می‌گیرد
        # خروجی همیشه اندازه مشخصِ output_size خواهد داشت
        self.average_pool = nn.AdaptiveAvgPool2d(output_size)

        # این pooling بیشترین مقدار هر ناحیه را حفظ می‌کند
        # برای عیب هایی که به صورت لکه یا خط واضح ظاهر می‌شوند می‌تواند مفید باشد
        self.max_pool = nn.AdaptiveMaxPool2d(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # خروجی average pooling و max pooling را در بعد کانال به هم متصل می‌کنیم
        # چون دو نوع pooling داریم، تعداد کانال‌های خروجی دو برابر می‌شود
        return torch.cat([self.average_pool(x), self.max_pool(x)], dim=1)


class DeeperCNN(nn.Module):
    """
    مدل اصلی CNN این بخش از پروژه.

    این مدل نسبت به SimpleCNN عمیق تر است،
    از بلوک های دو کانولوشنی استفاده می کند،
    attention کانالی دارد
    و در انتها average pooling و max pooling را با هم ترکیب می کند.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 6):
        # سازنده کلاس پدر را فراخوانی می‌کنیم
        super().__init__()

        # بخش استخراج ویژگی مدل را می‌سازیم
        # هرچه در لایه‌های بعدی پیش می‌رویم تعداد کانال‌ها بیشتر می‌شود
        # یعنی مدل ویژگی‌های متنوع تر و سطح بالاتری از تصویر استخراج می‌کند
        self.features = nn.Sequential(
            # بلوک اول از تصویر ورودی ویژگی‌های اولیه را می‌گیرد و اندازه تصویر را کمتر می‌کند
            DoubleConvBlock(in_channels, 64, downsample=True),

            # بلوک دوم روی ویژگی‌های ساخته شده کار می‌کند و کانال‌ها را بیشتر می‌کند
            DoubleConvBlock(64, 128, downsample=True),

            # بلوک سوم ویژگی‌های عمیق‌تری از بافت و شکل عیب می‌سازد
            DoubleConvBlock(128, 256, downsample=True),

            # بلوک آخر اندازه مکانی را دیگر کم نمی‌کند
            # چون نمی‌خواهیم قبل از pooling نهایی جزئیات خیلی زیاد از بین برود
            DoubleConvBlock(256, 512, downsample=False),
        )

        # بعد از feature extractor از pooling ترکیبی استفاده می‌کنیم
        # خروجی هر تصویری را به اندازه ثابت 4 در 4 تبدیل می‌کند
        # پس classifier بعدی همیشه ورودی با اندازه مشخص می‌گیرد
        self.pool = AdaptiveConcatPool2d((4, 4))

        # چون pooling ترکیبی average و max را کنار هم می گذارد
        # تعداد کانال‌های 512 به 1024 تبدیل می‌شود
        # پس ورودی Linear اول برابر 1024 * 4 * 4 است
        self.classifier = nn.Sequential(
            # Dropout برای کم کردن overfitting استفاده می‌شود
            nn.Dropout(0.35),

            # ویژگی‌های استخراج شده به یک فضای کوچک تر و قابل تصمیم گیری تبدیل می‌شوند
            nn.Linear(1024 * 4 * 4, 384),

            # BatchNorm روی خروجی fully connected کمک می‌کند آموزش پایدارتر باشد
            nn.BatchNorm1d(384),

            # ReLU غیرخطی بودن classifier را اضافه می‌کند
            nn.ReLU(inplace=True),

            # Dropout دوم قبل از لایه خروجی استفاده می‌شود
            nn.Dropout(0.25),

            # لایه نهایی برای هر کلاس یک logit تولید می‌کند
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # تصویر ورودی وارد بخش استخراج ویژگی می‌شود
        features = self.features(x)

        # feature map خروجی به اندازه ثابت تبدیل می‌شود
        # در این مرحله average pooling و max pooling هر دو استفاده می‌شوند
        pooled_features = self.pool(features)

        # خروجی pooling هنوز چهار بعدی است
        # برای ورود به fully connected باید به بردار تبدیل شود
        flattened_features = pooled_features.view(pooled_features.size(0), -1)

        # بردار نهایی وارد classifier می‌شود و logits کلاس‌ها تولید می‌شوند
        return self.classifier(flattened_features)



# خروجی accuracy را برای نمایش در قالب درصد آماده می‌کنیم
def format_optional_accuracy(value) -> str:
    # اگر مقداری برای نمایش وجود نداشته باشد، مقدار N/A برگردانده می‌شود
    if value is None:
        return "N/A"
    # برای جلوگیری از خطا، ورودی ابتدا به عدد اعشاری تبدیل می‌شود
    value = float(value)
    # اگر مقدار به صورت بازه صفر تا یک باشد، به درصد تبدیل می‌شود
    if value <= 1.0:
        value *= 100
    return f"{value:.2f}%"


# آماده‌سازی تصویر قبل از دادن به مدل‌های CNN
def buildCnnEvalTransform(imageSize=None, normMean=None, normStd=None):
    # اگر مقدار جداگانه‌ای داده نشده باشد، از تنظیمات اصلی پروژه استفاده می‌شود
    if imageSize is None:
        imageSize = IMG_SIZE
    if normMean is None:
        normMean = MEAN
    if normStd is None:
        normStd = STD

    # ترتیب این مراحل مهم است چون خروجی هر مرحله ورودی مرحله بعد است
    return transforms.Compose([
        transforms.Lambda(neu_preprocess_pil),
        transforms.Resize((imageSize, imageSize), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=normMean, std=normStd),
    ])


# checkpoint مدل SimpleCNN خوانده می‌شود و مدل برای مرحله پیش‌بینی آماده می‌شود
def load_simple_checkpoint(ckpt_path: Path, device: torch.device):
    # map_location باعث می‌شود checkpoint روی همان device انتخاب‌شده بارگذاری شود
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    # checkpoint جدیدتر علاوه بر وزن‌ها، اطلاعات ساخت مدل را هم نگه می‌دارد
    if isinstance(ckpt, dict) and "model_name" in ckpt:
        # پیش از بارگذاری، نوع مدل داخل checkpoint بررسی می‌شود
        if ckpt["model_name"] != "SimpleCNN":
            raise ValueError(f"Unsupported checkpoint for SimpleCNN: {ckpt.get('model_name')}")

        num_classes = ckpt["num_classes"]
        in_channels = ckpt["in_channels"]
        img_size = ckpt["img_size"]
        class_names = ckpt["class_names"]
        # برای سازگاری با نسخه‌های مختلف checkpoint، هر دو نام احتمالی بررسی می‌شود
        state_dict = ckpt.get("model_state", ckpt.get("model_state_dict"))
        if state_dict is None:
            raise KeyError("SimpleCNN checkpoint has no model_state/model_state_dict")
        norm_config = {
            "mean": ckpt.get("norm_mean", MEAN),
            "std": ckpt.get("norm_std", STD),
        }
    # در checkpoint قدیمی‌تر، فقط state_dict خام در اختیار است
    else:
        # حالت checkpoint قدیمی که فقط state_dict خام بوده
        num_classes = NUM_CLASSES
        in_channels = IN_CHANNELS
        img_size = IMG_SIZE
        class_names = CLASS_NAMES_REF
        state_dict = ckpt
        norm_config = {"mean": MEAN, "std": STD}

    # مدل با همان تنظیماتی ساخته می‌شود که وزن‌های ذخیره‌شده با آن سازگارند
    model = SimpleCNN(in_channels=in_channels, num_classes=num_classes, img_size=img_size)
    # وزن‌های ذخیره‌شده روی مدل بارگذاری می‌شوند
    model.load_state_dict(state_dict)
    # حالت eval مدل را برای inference آماده می‌کند و رفتار لایه‌هایی مثل Dropout را ثابت نگه می‌دارد
    model.to(device).eval()
    print(f"Loaded SimpleCNN from {ckpt_path}")
    return model, class_names, img_size, norm_config


# بارگذاری DeeperCNN مشابه SimpleCNN است، با این تفاوت که ساختار checkpoint آن مشخص‌تر است
def load_deeper_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    # این بررسی از بارگذاری checkpoint نامرتبط جلوگیری می‌کند
    if ckpt.get("model_name") != "DeeperCNN":
        raise ValueError(f"Unsupported checkpoint for DeeperCNN: {ckpt.get('model_name')}")

    # این مقادیر از checkpoint خوانده می‌شوند تا مدل مانند زمان آموزش ساخته شود
    num_classes = ckpt["num_classes"]
    in_channels = ckpt["in_channels"]
    img_size = ckpt["img_size"]
    class_names = ckpt["class_names"]
    norm_config = {"mean": ckpt["norm_mean"], "std": ckpt["norm_std"]}

    # پس از ساخت مدل، وزن‌های آموزش‌دیده در آن بارگذاری می‌شوند
    model = DeeperCNN(in_channels=in_channels, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Loaded DeeperCNN from {ckpt_path}")
    return model, class_names, img_size, norm_config


# transform مخصوص ResNet18
def build_resnet_eval_transform():
    # برای ResNet اندازه ورودی این پروژه ثابت گرفته شده
    resnetImgSize = 128
    resnetMean = [0.485, 0.456, 0.406]
    resnetStd = [0.229, 0.224, 0.225]

    # تصویر ابتدا RGB می‌شود و سپس resize و normalize روی آن انجام می‌گیرد
    return transforms.Compose([
        transforms.Lambda(to_rgb_image),
        transforms.Resize((resnetImgSize, resnetImgSize)),
        transforms.ToTensor(),
        transforms.Normalize(resnetMean, resnetStd),
    ])


# ResNet18 ساخته می‌شود و لایه خروجی آن با تعداد کلاس‌های پروژه هماهنگ می‌گردد
def load_resnet_checkpoint(ckpt_path: Path, device: torch.device):
    # weights=None یعنی فقط معماری مدل ساخته می‌شود و از وزن‌های آماده استفاده نمی‌کنیم
    model = models.resnet18(weights=None)
    # تعداد featureهای لایه آخر گرفته می‌شود تا fc جدید به‌درستی تعریف شود
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, NUM_CLASSES)

    # وزن‌های ذخیره‌شده پروژه از فایل checkpoint خوانده می‌شوند
    state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    print(f"Loaded ResNet18 from {ckpt_path}")
    return model


# پیش از شروع برنامه، وجود فایل checkpoint بررسی می‌شود
def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Make sure the models folder is next to app.py and contains all .pth files."
        )


# همه مدل‌ها و transformهای لازم در یک مرحله آماده می‌شوند
def load_all_models():
    # این متغیرها در بخش‌های دیگر GUI استفاده می‌شوند
    global simple_cnn, simple_loaded_classes, simple_loaded_size, simple_loaded_norm
    global loaded_model, loaded_classes, loaded_size, loaded_norm, deeperExternalTransform
    global resnetModel, resnetEvalTransform

    # اگر یکی از فایل‌ها وجود نداشته باشد، برنامه در همان ابتدا خطای مشخصی نمایش می‌دهد
    require_file(SIMPLE_CKPT)
    require_file(DEEPER_CKPT)
    require_file(RESNET_CKPT)

    # ابتدا مدل پایه بارگذاری می‌شود
    simple_cnn, simple_loaded_classes, simple_loaded_size, simple_loaded_norm = load_simple_checkpoint(SIMPLE_CKPT, DEVICE)

    # سپس مدل عمیق‌تر همراه با تنظیمات نرمال‌سازی خود بارگذاری می‌شود
    loaded_model, loaded_classes, loaded_size, loaded_norm = load_deeper_checkpoint(DEEPER_CKPT, DEVICE)
    deeperExternalTransform = buildCnnEvalTransform(
        imageSize=loaded_size,
        normMean=loaded_norm["mean"],
        normStd=loaded_norm["std"],
    )

    # در پایان، ResNet و transform مربوط به آن آماده می‌شوند
    resnetEvalTransform = build_resnet_eval_transform()
    resnetModel = load_resnet_checkpoint(RESNET_CKPT, DEVICE)



# %%
# ══════════════════════════════════════════════════════════════════════════════
# FINAL GUI │ SteelVision AI - Industrial Defect Inspection
# ══════════════════════════════════════════════════════════════════════════════

import os
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

import torch
import torch.nn.functional as F
from torchvision import transforms


# ══════════════════════════════════════════════════════════════════════════════
# رنگ ها و تنظیمات ظاهری
# ══════════════════════════════════════════════════════════════════════════════

bgColor = "#080a0d"
sideColor = "#0b0f14"
panelColor = "#11161d"
cardColor = "#161c24"
deepCardColor = "#0f141b"

borderColor = "#26313d"
lineColor = "#1e293b"

accentColor = "#f5b301"    
accentBlue = "#38bdf8"
successColor = "#22c55e"
dangerColor = "#ef4444"
warningColor = "#f97316"

textColor = "#f8fafc"
softTextColor = "#94a3b8"
dimTextColor = "#475569"


# ══════════════════════════════════════════════════════════════════════════════
# گرفتن کلاس واقعی از روی اسم فایل
# ══════════════════════════════════════════════════════════════════════════════

# نام بعضی فایل‌ها از نام کامل کلاس کوتاه‌تر است، بنابراین این نگاشت استفاده می‌شود
fileNameToClassMap = {
    "crazing": "crazing",
    "inclusion": "inclusion",
    "patches": "patches",
    "pitted": "pitted_surface",
    "pitted_surface": "pitted_surface",
    "rolled": "rolled-in_scale",
    "rolled-in_scale": "rolled-in_scale",
    "scratches": "scratches",
}


# کلاس واقعی تصویر، در صورت امکان، از روی نام فایل تشخیص داده می‌شود
def getTrueClassFromFileName(fileName, classNames=None):
    """
    اگر اسم فایل با نام کلاس شروع شده باشد، کلاس واقعی را از اسم فایل می خوانیم.
    مثلا:
    scratches6.jpg  -> scratches
    pitted5.jpg     -> pitted_surface

    اگر اسم فایل label نداشته باشد، مقدار None برمی گردد.
    """

    # فقط نام فایل بررسی می‌شود و مسیر کامل فایل نقشی ندارد
    fileName = os.path.basename(fileName).lower()

    # ابتدا prefixهای تعریف‌شده برای پروژه بررسی می‌شوند
    for prefix, className in fileNameToClassMap.items():
        if fileName.startswith(prefix):
            return className

    # اگر لیست کلاس‌ها داده شده باشد، نام کلاس‌ها نیز در نام فایل جست‌وجو می‌شود
    if classNames is not None:
        for className in classNames:
            if className.lower() in fileName:
                return className

    return None


# ══════════════════════════════════════════════════════════════════════════════
# توابع کمکی برای GUI
# ══════════════════════════════════════════════════════════════════════════════

# نام کلاس‌ها از متغیرهای آماده برنامه خوانده می‌شود
def getProjectClassNames():
    """
    این تابع اسم کلاس ها را از متغیرهای موجود در notebook می خواند.
    """

    # اولویت با متغیر اصلی نام کلاس‌ها است
    if "CLASS_NAMES" in globals():
        return CLASS_NAMES

    if "CLASS_NAMES_REF" in globals():
        return CLASS_NAMES_REF

    if "loaded_classes" in globals():
        return loaded_classes

    raise NameError("Class names were not found. CLASS_NAMES or loaded_classes is missing.")


# تصویر فقط برای نمایش در GUI کوچک می‌شود و نسخه اصلی حفظ می‌گردد
def resizeImageForGui(image, maxSize=(520, 390)):
    """
    تصویر را برای نمایش داخل GUI کوچک می کند.
    """

    # از تصویر کپی گرفته می‌شود تا thumbnail روی تصویر اصلی اثری نگذارد
    image = image.copy()
    image.thumbnail(maxSize)

    return ImageTk.PhotoImage(image)
# این نسخه از transform برای بخش GUI تعریف شده و مقدارهای جایگزین هم دارد
def buildCnnEvalTransform(imageSize=None, normMean=None, normStd=None):
    """
    این transform برای SimpleCNN و DeeperCNN استفاده می شود.
    اگر test_transform داخل notebook وجود نداشته باشد، GUI با این تابع خودش transform مناسب می سازد.
    """

    # اگر اندازه مدل مشخص نبود از مقدار پروژه یا 160 استفاده می‌کنیم
    if imageSize is None:
        imageSize = IMG_SIZE if "IMG_SIZE" in globals() else 160

    # اگر تابع پیش‌پردازش اصلی در دسترس نباشد، تصویر فقط به RGB تبدیل می‌شود
    preprocessFunc = globals().get(
        "neu_preprocess_pil",
        lambda image: image.convert("RGB")
    )

    # mean و std از مدل بارگذاری‌شده یا از تنظیمات اصلی پروژه گرفته می‌شوند
    if normMean is None or normStd is None:
        if "loaded_norm" in globals():
            normMean = loaded_norm["mean"]
            normStd = loaded_norm["std"]
        elif "MEAN" in globals() and "STD" in globals():
            normMean = MEAN
            normStd = STD
        else:
            normMean = [0.5, 0.5, 0.5]
            normStd = [0.5, 0.5, 0.5]

    # خروجی نهایی با قالب ورودی مورد انتظار مدل هماهنگ است
    return transforms.Compose([
        transforms.Lambda(preprocessFunc),
        transforms.Resize(
            (imageSize, imageSize),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=normMean,
            std=normStd
        ),
    ])

# با توجه به انتخاب کاربر، مدل و transform مناسب همان مدل برگردانده می‌شود
def getSelectedModelAndTransform(modelName):
    """
    بر اساس مدل انتخاب شده توسط کاربر، مدل و transform مناسب همان مدل را برمی گرداند.
    این نسخه دیگر به test_transform وابسته نیست.
    """

    # ابتدا لیست کلاس‌ها خوانده می‌شود، چون برای نمایش خروجی همه مدل‌ها لازم است
    classNames = getProjectClassNames()

    # ---------------------
    # SimpleCNN
    # ---------------------
    # بخش مربوط به SimpleCNN
    if modelName == "SimpleCNN":

        # اگر مدل هنوز بارگذاری نشده باشد، امکان ادامه پیش‌بینی وجود ندارد
        if "simple_cnn" not in globals():
            raise NameError(
                "simple_cnn was not found. "
                "Run the SimpleCNN loading or evaluation cell first."
            )

        model = simple_cnn
        transform = buildCnnEvalTransform(
            imageSize=IMG_SIZE if "IMG_SIZE" in globals() else 160
        )

    # ---------------------
    # DeeperCNN
    # ---------------------
    # بخش مربوط به DeeperCNN
    elif modelName == "DeeperCNN":

        # مدل DeeperCNN پس از بارگذاری در متغیر loaded_model نگه‌داری می‌شود
        if "loaded_model" in globals():
            model = loaded_model
            classNames = loaded_classes if "loaded_classes" in globals() else classNames

            # اگر transform آماده از قبل ساخته شده باشد، همان استفاده می‌شود
            if "deeperExternalTransform" in globals():
                transform = deeperExternalTransform

            else:
                imageSize = loaded_size if "loaded_size" in globals() else IMG_SIZE

                if "loaded_norm" in globals():
                    transform = buildCnnEvalTransform(
                        imageSize=imageSize,
                        normMean=loaded_norm["mean"],
                        normStd=loaded_norm["std"]
                    )
                else:
                    transform = buildCnnEvalTransform(imageSize=imageSize)

            # در نهایت transform مورد استفاده برای ورودی CNN مشخص می‌شود
            transform = buildCnnEvalTransform(
                imageSize=IMG_SIZE if "IMG_SIZE" in globals() else 160
            )

        else:
            raise NameError(
                "DeeperCNN model was not found. "
                "Run the DeeperCNN loading or evaluation cell first."
            )

    # ---------------------
    # ResNet18
    # ---------------------
    # بخش مربوط به ResNet18
    elif modelName == "ResNet18":

        if "resnetModel" in globals():
            model = resnetModel
        else:
            raise NameError(
                "ResNet18 model was not found. "
                "Run the ResNet18 loading or evaluation cell first."
            )

        # ResNet باید با transform مخصوص خود ورودی دریافت کند
        if "resnetEvalTransform" not in globals():
            raise NameError(
                "resnetEvalTransform was not found. "
                "Run the ResNet18 transform cell first."
            )

        transform = resnetEvalTransform

    else:
        raise ValueError(f"Unknown model name: {modelName}")

    # مدل انتخاب‌شده روی device اصلی قرار می‌گیرد و در حالت eval تنظیم می‌شود
    model = model.to(DEVICE)
    model.eval()

    return model, transform, classNames

# ══════════════════════════════════════════════════════════════════════════════
# کلاس اصلی GUI
# ══════════════════════════════════════════════════════════════════════════════

# کلاس اصلی برنامه که پنجره و رفتار کلی GUI را مدیریت می‌کند
class SteelVisionApp:
    # در این بخش مقداردهی اولیه پنجره و وضعیت برنامه انجام می‌شود
    def __init__(self, root):
        self.root = root
        self.root.title("SteelVision AI")

        # اندازه پیش‌فرض پنجره
        winW = 1220
        winH = 800

        self.root.geometry(f"{winW}x{winH}")
        self.root.minsize(1160, 680)
        self.root.configure(bg=bgColor)

        # پنجره در مرکز صفحه قرار داده می‌شود
        self.root.update_idletasks()

        screenW = self.root.winfo_screenwidth()
        screenH = self.root.winfo_screenheight()

        startX = (screenW // 2) - (winW // 2)
        startY = (screenH // 2) - (winH // 2) -45

        self.root.geometry(f"{winW}x{winH}+{startX}+{startY}")

        # متغیرهای مربوط به تصویر انتخاب‌شده
        self.imagePath = None
        self.originalImage = None
        self.tkOriginal = None

        # مدل پیش‌فرض برنامه ResNet18 است
        self.selectedModelName = "ResNet18"
        self.modelButtons = {}

        # آمار مربوط به همین اجرای برنامه در این بخش نگه‌داری می‌شود
        # اگر نام فایل شامل label باشد، نتیجه درست یا غلط بودن prediction در این آمار ثبت می‌شود
        self.sessionStats = {
            "SimpleCNN": {"correct": 0, "total": 0},
            "DeeperCNN": {"correct": 0, "total": 0},
            "ResNet18": {"correct": 0, "total": 0},
        }

        # این set از ثبت چندباره یک تصویر برای یک مدل جلوگیری می‌کند
        # برای جلوگیری از محاسبه چندباره accuracy روی یک تصویر و مدل مشخص
        self.scoredSamples = set()

        self.makeFonts()
        self.makeUi()

    # ══════════════════════════════════════════════════════════════════════════
    # ساخت فونت ها
    # ══════════════════════════════════════════════════════════════════════════

    # فونت‌ها در یک بخش تعریف می‌شوند تا ظاهر برنامه یکدست بماند
    def makeFonts(self):
        self.fontMonoTiny = ("Courier New", 8, "bold")
        self.fontMonoSmall = ("Courier New", 9, "bold")
        self.fontMonoMed = ("Courier New", 10, "bold")
        self.fontMonoLarge = ("Courier New", 12, "bold")

        self.fontNormalSmall = ("Segoe UI", 9)
        self.fontNormalMed = ("Segoe UI", 10)
        self.fontNormalBold = ("Segoe UI", 10, "bold")
        self.fontTitle = ("Segoe UI", 18, "bold")
        self.fontBigResult = ("Segoe UI", 24, "bold")

    # ══════════════════════════════════════════════════════════════════════════
    # ساخت ظاهر کلی
    # ══════════════════════════════════════════════════════════════════════════

    # بدنه اصلی UI از سه بخش header، layout و footer ساخته می‌شود
    def makeUi(self):
        self.makeHeader()
        self.makeMainLayout()
        self.makeFooter()

    # بخش بالای پنجره عنوان برنامه و وضعیت مدل را نشان می‌دهد
    def makeHeader(self):
        headerFrame = tk.Frame(self.root, bg=bgColor)
        headerFrame.pack(fill="x", padx=24, pady=(18, 10))

        leftFrame = tk.Frame(headerFrame, bg=bgColor)
        leftFrame.pack(side="left")

        tk.Label(
            leftFrame,
            text="STEELVISION AI",
            bg=bgColor,
            fg=accentColor,
            font=("Courier New", 22, "bold")
        ).pack(anchor="w")

        tk.Label(
            leftFrame,
            text="Industrial Surface Defect Inspection System",
            bg=bgColor,
            fg=softTextColor,
            font=self.fontMonoSmall
        ).pack(anchor="w", pady=(2, 0))

        rightFrame = tk.Frame(headerFrame, bg=bgColor)
        rightFrame.pack(side="right")

        tk.Label(
            rightFrame,
            text="● MODEL READY",
            bg=panelColor,
            fg=successColor,
            font=self.fontMonoSmall,
            padx=12,
            pady=5
        ).pack(side="left", padx=6)

        tk.Label(
            rightFrame,
            text="NEU-DET",
            bg=deepCardColor,
            fg=accentBlue,
            font=self.fontMonoSmall,
            padx=12,
            pady=5
        ).pack(side="left", padx=6)

        tk.Frame(
            self.root,
            bg=borderColor,
            height=1
        ).pack(fill="x", padx=24)

    # سه ستون اصلی برنامه در این بخش چیده می‌شوند
    def makeMainLayout(self):
        mainFrame = tk.Frame(self.root, bg=bgColor)
        mainFrame.pack(fill="both", expand=True, padx=24, pady=18)

        mainFrame.grid_columnconfigure(0, weight=0)
        mainFrame.grid_columnconfigure(1, weight=1)
        mainFrame.grid_columnconfigure(2, weight=0)
        mainFrame.grid_rowconfigure(0, weight=1)

        self.makeSidebar(mainFrame)
        self.makeImageViewer(mainFrame)
        self.makeResultPanel(mainFrame)

    # پایین پنجره برای نمایش پیام‌های وضعیت استفاده می‌شود
    def makeFooter(self):
        footerFrame = tk.Frame(self.root, bg=sideColor, height=34)
        footerFrame.pack(fill="x", padx=24, pady=(0, 16))
        footerFrame.pack_propagate(False)

        tk.Label(
            footerFrame,
            text="◈",
            bg=sideColor,
            fg=accentColor,
            font=self.fontMonoMed
        ).pack(side="left", padx=(12, 8))

        self.statusLabel = tk.Label(
            footerFrame,
            text="Load an image, select a model, then run inspection.",
            bg=sideColor,
            fg=softTextColor,
            font=self.fontMonoSmall,
            anchor="w"
        )
        self.statusLabel.pack(side="left", fill="x", expand=True)

    # ══════════════════════════════════════════════════════════════════════════
    # Sidebar
    # ══════════════════════════════════════════════════════════════════════════

    # در سمت چپ برنامه، دکمه‌های انتخاب مدل و عملیات اصلی قرار دارند
    def makeSidebar(self, parent):
        sideFrame = tk.Frame(
            parent,
            bg=sideColor,
            width=230,
            highlightbackground=borderColor,
            highlightthickness=1
        )
        sideFrame.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        sideFrame.grid_propagate(False)

        tk.Label(
            sideFrame,
            text="CONTROL PANEL",
            bg=sideColor,
            fg=accentColor,
            font=self.fontMonoMed
        ).pack(anchor="w", padx=16, pady=(18, 4))

        tk.Label(
            sideFrame,
            text="Choose model",
            bg=sideColor,
            fg=softTextColor,
            font=self.fontMonoSmall
        ).pack(anchor="w", padx=16, pady=(0, 14))

        # دکمه‌های مدل‌ها به‌ترتیب ساخته می‌شوند
        self.makeModelButton(
            sideFrame,
            "SimpleCNN",
            "Baseline CNN"
        ).pack(fill="x", padx=16, pady=5)

        self.makeModelButton(
            sideFrame,
            "DeeperCNN",
            "Proposed CNN"
        ).pack(fill="x", padx=16, pady=5)

        self.makeModelButton(
            sideFrame,
            "ResNet18",
            "Transfer learning"
        ).pack(fill="x", padx=16, pady=5)

        tk.Frame(sideFrame, bg=lineColor, height=1).pack(fill="x", padx=16, pady=18)

        # دکمه‌های اصلی کار با تصویر
        self.makeActionButton(
            sideFrame,
            "▲  LOAD IMAGE",
            self.loadImage,
            "#1f2937",
            textColor
        ).pack(fill="x", padx=16, pady=6)

        self.makeActionButton(
            sideFrame,
            "▶  RUN INSPECTION",
            self.predictImage,
            accentColor,
            "#111827"
        ).pack(fill="x", padx=16, pady=6)

        self.makeActionButton(
            sideFrame,
            "✕  CLEAR",
            self.clearAll,
            "#3a0a0a",
            dangerColor
        ).pack(fill="x", padx=16, pady=6)

        tk.Frame(sideFrame, bg=lineColor, height=1).pack(fill="x", padx=16, pady=18)

        # انتخاب اولیه مدل روی ظاهر دکمه‌ها اعمال می‌شود
        self.selectModel(self.selectedModelName)

    # هر دکمه مدل یک frame قابل کلیک با عنوان و توضیح کوتاه است
    def makeModelButton(self, parent, modelName, description):
        frame = tk.Frame(
            parent,
            bg=deepCardColor,
            highlightbackground=borderColor,
            highlightthickness=1,
            cursor="hand2"
        )

        titleLabel = tk.Label(
            frame,
            text=modelName,
            bg=deepCardColor,
            fg=textColor,
            font=self.fontMonoMed,
            anchor="w",
            cursor="hand2"
        )
        titleLabel.pack(anchor="w", padx=12, pady=(8, 0))

        descLabel = tk.Label(
            frame,
            text=description,
            bg=deepCardColor,
            fg=softTextColor,
            font=self.fontMonoTiny,
            anchor="w",
            cursor="hand2"
        )
        descLabel.pack(anchor="w", padx=12, pady=(1, 8))

        # با کلیک روی کارت یا متن‌های داخل آن، مدل انتخاب می‌شود
        frame.bind("<Button-1>", lambda event: self.selectModel(modelName))
        titleLabel.bind("<Button-1>", lambda event: self.selectModel(modelName))
        descLabel.bind("<Button-1>", lambda event: self.selectModel(modelName))

        self.modelButtons[modelName] = {
            "frame": frame,
            "title": titleLabel,
            "desc": descLabel,
        }

        return frame

    # مدل انتخاب‌شده ذخیره می‌شود و ظاهر دکمه‌ها تغییر می‌کند
    def selectModel(self, modelName):
        self.selectedModelName = modelName

        # فقط مدل فعال رنگ accent می‌گیرد
        for name, widgets in self.modelButtons.items():
            if name == modelName:
                bg = "#2a2108"
                fg = accentColor
                border = accentColor
            else:
                bg = deepCardColor
                fg = textColor
                border = borderColor

            widgets["frame"].config(bg=bg, highlightbackground=border)
            widgets["title"].config(bg=bg, fg=fg)
            widgets["desc"].config(bg=bg, fg=softTextColor)


        # اگر footer ساخته شده باشد، وضعیت انتخاب مدل نیز نمایش داده می‌شود
        if hasattr(self, "statusLabel"):
            self.statusLabel.config(
                text=f"Selected model: {modelName}. Load an image and run inspection."
            )

    # این تابع ساخت دکمه‌های sidebar را یکدست نگه می‌دارد
    def makeActionButton(self, parent, text, commandFunc, bg, fg):
        button = tk.Button(
            parent,
            text=text,
            command=commandFunc,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            font=self.fontMonoSmall,
            relief="flat",
            bd=0,
            padx=12,
            pady=10,
            cursor="hand2"
        )

        return button

    # ══════════════════════════════════════════════════════════════════════════
    # پنل تصویر
    # ══════════════════════════════════════════════════════════════════════════

    # پنل وسط برای نمایش تصویر ورودی است
    def makeImageViewer(self, parent):
        imageFrame = tk.Frame(
            parent,
            bg=panelColor,
            highlightbackground=borderColor,
            highlightthickness=1
        )
        imageFrame.grid(row=0, column=1, sticky="nsew", padx=0)
        imageFrame.grid_rowconfigure(1, weight=1)
        imageFrame.grid_columnconfigure(0, weight=1)

        headerFrame = tk.Frame(imageFrame, bg=panelColor, height=44)
        headerFrame.grid(row=0, column=0, sticky="ew")
        headerFrame.grid_propagate(False)

        tk.Label(
            headerFrame,
            text="INPUT SAMPLE",
            bg=panelColor,
            fg=accentBlue,
            font=self.fontMonoMed
        ).pack(side="left", padx=16)

        # نام فایل پس از انتخاب تصویر در این بخش نمایش داده می‌شود
        self.fileBadgeLabel = tk.Label(
            headerFrame,
            text="NO FILE",
            bg=deepCardColor,
            fg=softTextColor,
            font=self.fontMonoTiny,
            padx=10,
            pady=3
        )
        self.fileBadgeLabel.pack(side="right", padx=14)

        tk.Frame(imageFrame, bg=lineColor, height=1).grid(row=1, column=0, sticky="new")

        imageBox = tk.Frame(imageFrame, bg=panelColor)
        imageBox.grid(row=1, column=0, sticky="nsew", padx=18, pady=18)

        # تا پیش از انتخاب تصویر، متن placeholder نمایش داده می‌شود
        self.imageLabel = tk.Label(
            imageBox,
            bg=panelColor,
            text="NO IMAGE LOADED",
            fg=dimTextColor,
            font=self.fontMonoLarge
        )
        self.imageLabel.pack(expand=True)

        footerFrame = tk.Frame(imageFrame, bg=deepCardColor, height=42)
        footerFrame.grid(row=2, column=0, sticky="ew")
        footerFrame.grid_propagate(False)

        # اطلاعات ساده تصویر مثل اسم و اندازه پایین پنل می‌آید
        self.imageInfoLabel = tk.Label(
            footerFrame,
            text="Image size: —",
            bg=deepCardColor,
            fg=softTextColor,
            font=self.fontMonoSmall,
            anchor="w"
        )
        self.imageInfoLabel.pack(side="left", padx=14)

    # ══════════════════════════════════════════════════════════════════════════
    # پنل نتیجه
    # ══════════════════════════════════════════════════════════════════════════

    # پنل سمت راست نتیجه مدل را نمایش می‌دهد
    def makeResultPanel(self, parent):
        resultFrame = tk.Frame(
            parent,
            bg=panelColor,
            width=360,
            highlightbackground=borderColor,
            highlightthickness=1
        )
        resultFrame.grid(row=0, column=2, sticky="ns", padx=(14, 0))
        resultFrame.grid_propagate(False)

        tk.Label(
            resultFrame,
            text="INSPECTION RESULT",
            bg=panelColor,
            fg=accentColor,
            font=self.fontMonoMed
        ).pack(anchor="w", padx=18, pady=(18, 4))

        tk.Label(
            resultFrame,
            text="Predicted defect class",
            bg=panelColor,
            fg=softTextColor,
            font=self.fontMonoSmall
        ).pack(anchor="w", padx=18, pady=(0, 14))

        # کلاس پیش‌بینی‌شده اصلی با فونت بزرگ نمایش داده می‌شود
        self.predictionBadge = tk.Label(
            resultFrame,
            text="—",
            bg="#2a2108",
            fg=accentColor,
            font=self.fontBigResult,
            padx=14,
            pady=12,
            anchor="center"
        )
        self.predictionBadge.pack(fill="x", padx=18, pady=(0, 18))

        self.confidenceTextLabel = tk.Label(
            resultFrame,
            text="Confidence: —",
            bg=panelColor,
            fg=textColor,
            font=self.fontMonoLarge,
            anchor="w"
        )
        self.confidenceTextLabel.pack(fill="x", padx=18, pady=(0, 6))

        # این canvas برای نمایش نوار confidence استفاده می‌شود
        self.confidenceCanvas = tk.Canvas(
            resultFrame,
            width=320,
            height=18,
            bg=panelColor,
            highlightthickness=0
        )
        self.confidenceCanvas.pack(fill="x", padx=18, pady=(0, 18))

        self.trueClassLabel = tk.Label(
            resultFrame,
            text="True class: —",
            bg=panelColor,
            fg=softTextColor,
            font=self.fontMonoMed,
            anchor="w"
        )
        self.trueClassLabel.pack(fill="x", padx=18, pady=(0, 8))

        self.correctLabel = tk.Label(
            resultFrame,
            text="Status: —",
            bg=panelColor,
            fg=softTextColor,
            font=self.fontMonoLarge,
            anchor="w"
        )
        self.correctLabel.pack(fill="x", padx=18, pady=(0, 16))

        tk.Frame(resultFrame, bg=lineColor, height=1).pack(fill="x", padx=18, pady=10)

        tk.Label(
            resultFrame,
            text="TOP-3 PREDICTIONS",
            bg=panelColor,
            fg=accentBlue,
            font=self.fontMonoSmall
        ).pack(anchor="w", padx=18, pady=(8, 10))

        # سه ردیف برای نمایش سه پیش‌بینی برتر نگه‌داری می‌شود
        self.topRows = []

        # هر ردیف شامل نام کلاس، درصد و نوار مخصوص خود است
        for rank in range(3):
            rowFrame = tk.Frame(resultFrame, bg=panelColor)
            rowFrame.pack(fill="x", padx=18, pady=6)

            nameLabel = tk.Label(
                rowFrame,
                text=f"{rank + 1}. —",
                bg=panelColor,
                fg=textColor,
                font=self.fontMonoSmall,
                anchor="w"
            )
            nameLabel.pack(fill="x")

            valueLabel = tk.Label(
                rowFrame,
                text="—",
                bg=panelColor,
                fg=softTextColor,
                font=self.fontMonoTiny,
                anchor="w"
            )
            valueLabel.pack(fill="x", pady=(1, 3))

            barCanvas = tk.Canvas(
                rowFrame,
                width=310,
                height=10,
                bg=panelColor,
                highlightthickness=0
            )
            barCanvas.pack(fill="x")

            self.topRows.append({
                "name": nameLabel,
                "value": valueLabel,
                "bar": barCanvas,
            })

        tk.Frame(resultFrame, bg=lineColor, height=1).pack(fill="x", padx=18, pady=18)

        # پایین پنل مشخص می‌کنیم نتیجه مربوط به کدام مدل بوده
        self.modelInfoLabel = tk.Label(
        resultFrame,
        text=f"Model: {self.selectedModelName}",
        bg=panelColor,
        fg=softTextColor,
        font=self.fontMonoSmall,
        anchor="w"
    )
        self.modelInfoLabel.pack(fill="x", padx=18)

        self.drawBar(self.confidenceCanvas, 0, accentColor)

    # ══════════════════════════════════════════════════════════════════════════
    # رسم bar ها
    # ══════════════════════════════════════════════════════════════════════════

    # یک نوار درصدی ساده داخل canvas رسم می‌شود
    def drawBar(self, canvas, percent, color):
        canvas.delete("all")

        width = int(canvas["width"])
        height = int(canvas["height"])

        # درصد بین صفر تا صد محدود می‌شود تا نوار به‌درستی رسم شود
        percent = max(0, min(100, percent))
        fillWidth = int(width * percent / 100)

        # ابتدا پس‌زمینه نوار رسم می‌شود
        canvas.create_rectangle(
            0,
            0,
            width,
            height,
            fill="#0b0f14",
            outline=borderColor
        )

        # اگر درصد بیشتر از صفر باشد، بخش رنگی نوار نیز رسم می‌شود
        if fillWidth > 0:
            canvas.create_rectangle(
                0,
                0,
                fillWidth,
                height,
                fill=color,
                outline=""
            )

    # ══════════════════════════════════════════════════════════════════════════
    # عملیات اصلی برنامه
    # ══════════════════════════════════════════════════════════════════════════

    # انتخاب تصویر از سیستم و نمایش آن داخل GUI
    def loadImage(self):
        path = filedialog.askopenfilename(
            title="Select steel defect image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*")
            ],
        )

        # اگر کاربر پنجره انتخاب فایل را ببندد، تابع بدون تغییر برمی‌گردد
        if not path:
            return

        # تصویر به RGB تبدیل می‌شود تا ورودی مدل‌ها یکسان باشد
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            messagebox.showerror("Error", "Could not load image.")
            return

        # مسیر و خود تصویر برای مرحله predict ذخیره می‌شوند
        self.imagePath = path
        self.originalImage = image

        # نسخه مخصوص نمایش ساخته می‌شود و تصویر اصلی برای مدل حفظ می‌گردد
        self.tkOriginal = resizeImageForGui(image)
        self.imageLabel.config(image=self.tkOriginal, text="")

        imageW, imageH = image.size
        fileName = os.path.basename(path)

        self.fileBadgeLabel.config(text=fileName)
        self.imageInfoLabel.config(text=f"{fileName}  |  {imageW}×{imageH} px")

        # با عکس جدید نتیجه قبلی دیگر معتبر نیست
        self.clearPredictionOnly()

        self.statusLabel.config(
            text="Image loaded. Select a model and run inspection."
        )

    # اجرای predict روی تصویر فعلی با مدل انتخاب‌شده
    def predictImage(self):
        # بدون تصویر، اجرای predict امکان‌پذیر نیست
        if self.originalImage is None or self.imagePath is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return

        # نام مدل انتخاب‌شده برای نمایش و ثبت آمار نگه‌داری می‌شود
        selectedModel = self.selectedModelName

        # مدل و transform متناسب با انتخاب کاربر دریافت می‌شود
        try:
            model, transform, classNames = getSelectedModelAndTransform(selectedModel)
        except Exception as error:
            messagebox.showerror("Model Error", str(error))
            return

        # تصویر به tensor تبدیل می‌شود و بعد batch dimension به آن اضافه می‌گردد
        try:
            inputTensor = transform(self.originalImage).unsqueeze(0).to(DEVICE)

            # این بخش فقط برای inference است و به محاسبه gradient نیازی ندارد
            with torch.no_grad():
                outputs = model(inputTensor)
                probabilities = F.softmax(outputs, dim=1)[0]

        except Exception as error:
            messagebox.showerror("Prediction Error", str(error))
            return

        # سه کلاس با بیشترین احتمال جدا می‌شوند
        topProbabilities, topIndices = torch.topk(probabilities, k=3)

        # رتبه اول همان prediction اصلی برنامه است
        predictedIndex = topIndices[0].item()
        predictedClass = classNames[predictedIndex]
        confidence = topProbabilities[0].item() * 100

        # اگر نام فایل شامل label باشد، برای مقایسه با prediction استفاده می‌شود
        trueClass = getTrueClassFromFileName(
            self.imagePath,
            classNames=classNames
        )

        # ---------------------
        # نمایش prediction اصلی
        # ---------------------

        # نتیجه اصلی روی badge بزرگ نمایش داده می‌شود
        self.predictionBadge.config(
            text=predictedClass.upper()
        )

        self.confidenceTextLabel.config(
            text=f"Confidence: {confidence:.2f}%"
        )

        # confidence هم به صورت عددی و هم با نوار نمایش داده می‌شود
        self.drawBar(
            self.confidenceCanvas,
            confidence,
            accentColor if confidence >= 70 else warningColor
        )

        self.trueClassLabel.config(
            text=f"True class: {trueClass}" if trueClass is not None else "True class: not found in filename"
        )

        # ---------------------
        # اگر کلاس واقعی از نام فایل تشخیص داده شود، درست یا غلط بودن prediction بررسی می‌شود
        # ---------------------

        # اگر label واقعی مشخص نشود، نمونه وارد محاسبه accuracy نمی‌شود
        if trueClass is None:
            self.correctLabel.config(
                text="Status: not scored",
                fg=softTextColor
            )

        # وقتی label مشخص باشد، نتیجه به صورت correct یا wrong نمایش داده می‌شود
        else:
            isCorrect = predictedClass == trueClass

            if isCorrect:
                self.correctLabel.config(
                    text="Status: CORRECT",
                    fg=successColor
                )
            else:
                self.correctLabel.config(
                    text="Status: WRONG",
                    fg=dangerColor
                )

            # برای session accuracy، هر تصویر برای هر مدل فقط یک بار ثبت می‌شود
            sampleKey = (selectedModel, os.path.abspath(self.imagePath))

            # برای هر ترکیب مدل و تصویر فقط یک بار آمار ثبت می‌کنیم
            if sampleKey not in self.scoredSamples:
                self.scoredSamples.add(sampleKey)

                self.sessionStats[selectedModel]["total"] += 1

                if isCorrect:
                    self.sessionStats[selectedModel]["correct"] += 1

        # ---------------------
        # نمایش Top-3 prediction ها
        # ---------------------

        # ردیف‌های Top-3 با نام کلاس و درصد مربوطه تکمیل می‌شوند
        for rank in range(3):
            classIndex = topIndices[rank].item()
            className = classNames[classIndex]
            probValue = topProbabilities[rank].item() * 100

            self.topRows[rank]["name"].config(
                text=f"{rank + 1}. {className}"
            )

            self.topRows[rank]["value"].config(
                text=f"{probValue:.2f}%"
            )

            # رتبه اول رنگ اصلی می‌گیرد و رتبه‌های بعدی با رنگ آبی نمایش داده می‌شوند
            barColor = accentColor if rank == 0 else accentBlue

            self.drawBar(
                self.topRows[rank]["bar"],
                probValue,
                barColor
            )

        self.modelInfoLabel.config(
            text=f"Model: {selectedModel}"
        )

    # فقط نتیجه prediction پاک می‌شود و تصویر انتخاب‌شده باقی می‌ماند
    def clearPredictionOnly(self):
        self.predictionBadge.config(text="—")
        self.confidenceTextLabel.config(text="Confidence: —")
        self.trueClassLabel.config(text="True class: —")
        self.correctLabel.config(text="Status: —", fg=softTextColor)
        self.modelInfoLabel.config(text=f"Model: {self.selectedModelName}")

        # نوار اصلی نیز به مقدار صفر برگردانده می‌شود
        self.drawBar(self.confidenceCanvas, 0, accentColor)

        # بخش Top-3 نیز خالی می‌شود
        for rank in range(3):
            self.topRows[rank]["name"].config(text=f"{rank + 1}. —")
            self.topRows[rank]["value"].config(text="—")
            self.drawBar(self.topRows[rank]["bar"], 0, accentBlue)

    # وضعیت برنامه به حالت اولیه برگردانده می‌شود
    def clearAll(self):
        self.imagePath = None
        self.originalImage = None
        self.tkOriginal = None

        # تصویر و اطلاعات فایل از UI پاک می‌شوند
        self.imageLabel.config(image="", text="NO IMAGE LOADED")
        self.fileBadgeLabel.config(text="NO FILE")
        self.imageInfoLabel.config(text="Image size: —")

        self.clearPredictionOnly()

        self.statusLabel.config(
            text="Cleared. Load an image, select a model, then run inspection."
        )



# اجرای مستقیم فایل از این بخش شروع می‌شود
if __name__ == "__main__":
    # قبل از ساخت پنجره، بارگذاری مدل‌ها بررسی می‌شود
    try:
        load_all_models()
    except Exception as exc:
        # اگر checkpointها پیدا نشوند، خطا به صورت واضح نمایش داده می‌شود
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("SteelVision AI - Startup Error", str(exc))
        raise

    # اگر مدل‌ها درست بارگذاری شده باشند، برنامه GUI اجرا می‌شود
    root = tk.Tk()
    app = SteelVisionApp(root)
    root.mainloop()

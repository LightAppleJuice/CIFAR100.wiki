## Baseline
В качестве baseline системы была выбрана CNN сеть, состоящая из нескольких блоков VGG сети. 
То есть блоки вида Conv2d->ReLU->Conv2d->ReLU->MaxPool, для классификации используются 2 линейных слоя с ReLU активацией.
Реализация модели: nn/cnn.py, конфигурационыый файл с настройками: configs/cnn.json
Обучение проходило на нормализованных данных, аугментация не применялась.

На первой итерации была проанализирована зависимость качества от количества слоев и количества фильтров
Модель выбиралась как лучшая на тестовом датасете
| Количество слоев в VGG блоках |Параметров| Train Accuracy | Test Accuracy | Детали |
|--------------|----------------|---------------|---------------|---------------|
| [16]         |842,268 |     0.635      |      0.365    | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9 |
| [32]     |1,668,844|     0.738      |   0.395       | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9  |
| [16, 32]     | 446,556|     0.723      |   0.4       | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9 |
| [16, 32, 64]     | 297,180|     0.65      |   0.415       | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9 |
| [32, 64]     | 905,060|     0.811      |   0.434       | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9 |
| [32, 64, 128]     | 716,908|     0.813      |   0.412       | constant lr = 0.01, 100 epochs, batch_size = 256, SGD momentum=0.9 |

Исходя из полученных результатов и беря во внимание количество параметров, для дальнейших экспериментов была выбрана архитектура с 3 VGG блоками с [16, 32, 64] фильтрами соответсвенно. Время, требуемое на прохождение одной эпохи на GPU у последних трех сетей приблизительно одинаково (около 30 сек), поэтому это не рассматривалось как критерий.

Архитектура baseline системы
----------------------------------------------------------------
        Layer (type)               Output Shape         Param
----------------------------------------------------------------
            Conv2d-1           [-1, 16, 32, 32]             448
              ReLU-2           [-1, 16, 32, 32]               0
            Conv2d-3           [-1, 16, 32, 32]           2,320
              ReLU-4           [-1, 16, 32, 32]               0
         MaxPool2d-5           [-1, 16, 16, 16]               0
            Conv2d-6           [-1, 32, 16, 16]           4,640
              ReLU-7           [-1, 32, 16, 16]               0
            Conv2d-8           [-1, 32, 16, 16]           9,248
              ReLU-9           [-1, 32, 16, 16]               0
        MaxPool2d-10             [-1, 32, 8, 8]               0
           Conv2d-11             [-1, 64, 8, 8]          18,496
             ReLU-12             [-1, 64, 8, 8]               0
           Conv2d-13             [-1, 64, 8, 8]          36,928
             ReLU-14             [-1, 64, 8, 8]               0
        MaxPool2d-15             [-1, 64, 4, 4]               0
           Linear-16                  [-1, 200]         205,000
             ReLU-17                  [-1, 200]               0
           Linear-18                  [-1, 100]          20,100
----------------------------------------------------------------
Total params: 297,180 
Trainable params: 297,180 
Non-trainable params: 0

Input size (MB): 0.01 
Forward/backward pass size (MB): 0.93 
Params size (MB): 1.13 
Estimated Total Size (MB): 2.08

Сеть очень быстро насыщается и происходит переобучение. Для улучшения качества на тестовом датасете предприняты следующие модификации

| Модификации | Мотивация| Train Accuracy | Test Accuracy | Комментарий | Графики(Accuracy&Mean_loss)|
|--------------|--------------|----------------|---------------|---------------|----|
| Baseline | | 0.65 | 0.415 | | |
| Аугментация v1: padding + random crop, random horizontal flip, 200 epochs | Сеть быстро переобучается, аугментация из базовых примеров |     0.663      |      0.515    | качество на тестовом множетсве выросло, сходится значительно дольше (количество эпох увеличено), переобучение есть| |
| Аугментация v2: только fancyPCA | идея посмотреть в сторону других аугментаций. Аугментация аналогична работе ImageNet Classification with Deep Convolutional Neural Networks, но PCA проводится для картинки, не для обучающего множества.|     0.718      |      0.485 | Довольно быстро начинает переобучаться| |
| + SGD weight decay=1e-4     | с целью избежать переобучения |     -      |     -    | не дало заметного эффекта| |
| + Dropout перед последним линейным слоем     | с целью избежать переобучения|     0.6193      |      0.542    | помогло, но долго обучается, можно добиться лучшего результата на большем количестве эпох| |
| + BatchNorm после каждого conv | попытки добиться сходимости побыстрее|     0.658      |      0.576    | помогло, но не сильно| |
| + SGD nesterov 0.9 | для ускорения обучения |     0.688      |      0.593    | помогло, но тоже не сильно| |
| + lr policy: lr*0.1 каждые 150 эпох, всего 400 эпох  | предыдущие эксперименты |     0.699      |      0.608    | заметно улучшение после однократного понижения lr, после второго эффекта не видно| |
|lr = 0.01, *0.1 после 80, 120, 160 эпохи, всего 300 |Предыдущий экспермент показал улучшение качества после уменьшения lr, возможно слишком поздно, [Статья](https://arxiv.org/pdf/1708.04552.pdf)|0.65|0.61 | | |
|lr: ReduceLROnPlateau, 300 эпох |попытки найти оптимальную политику|0.6589|0.593|уменьшение lr на 159 (1.0e-03) и 224 (1.0e-04). Не лучше фиксированных точек понижения lr| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lr_reduce_on_plateau/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lr_reduce_on_plateau/Loss_%7BMean%20loss%7D.svg)|
|MAxFeatureMap активация для предпоследнего линейного слоя, Dropout 0.5, lr = 0.1, *0.1 после 80, 120, 160 эпохи, всего 300| Maxout сети на этой задаче показывают улучшение + собственный опыт| 0.698 | 0.633 | Прирост качества может быть обусловлен в том числе увеличением количества параметров из-за MFM (стало 502,628) |![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_linear/Accuracy_acc_mfm_lin.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_linear/Loss__Mean_loss_mfm_lin.svg)|
|MFM c уменьшенным линейным слоем (размер эмбеддингов уменьшился с 200 до 100)| для чистоты эксперимента | 0.68 | 0.618| прирост на 0.008 в качестве относительно аналогичного теста без mfm| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Loss__Mean_loss.svg)| 
|MFM c уменьшенным линейным слоем + MFM для конволюционных слоев | прирост качества эксперименте с MFM на линейном слое | 0.719 | 0.635| Аналогичное качество при меньшем количестве параметров (359,260), чем с MFM на линейном слое при исходном размере эмбедингов (200), однако качество на обучающем множестве выше. Начальный lr = 0.01.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Loss__Mean_loss.svg)| 
|MFM для линейного и конволюционных слоев, размер эмбеддингов 200 | сеть с большим размеров эмбеддингов показала лучший результат | 0.776| 0.65| кол-во параметров (526,260). Начальный lr = 0.01.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear/Loss__Mean_loss.svg)| 
|OneCycleLR policy + dropout 0.7 | [Статья](https://arxiv.org/pdf/1708.07120.pdf) демонстрирует прирост на cifar-10 | 0.798| 0.652| Диапазон значений lr был подобран c помощью lr range test как минимальное и максимальное значение, на котором наблюдается снижение loss-а (1e-5 - 1e-2), всего 500 эпох| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/Loss__Mean_loss.svg) ![LR](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/LR.svg)| 
| | В оригинальной статье говорится о супер сходимости и на Cifar-10 получается получить более высокое качество на более ранних эпохах. Дополнительно уточнены границы LR. Диапазон значений lr (1e-5 - 2e-2), 300 эпох|0.757| 0.657| Судя по графикам видно, что loss начинает увеличиваться немного в близи lr = 2e-2, можно сделать меньше в следующих экспериментах, доп эксперименты показали, что при lr < 1e-5 качество на тесте уже не повышается, так что эта граница оптимальна, что согласуется с lr range тестом.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr_300/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr_300/Loss__Mean_loss_.svg) | 
|+ avg pooling вместо maxpool на последнем cnn слое| avg pooling представляет собой более 'мягкий' вариант пулирования, и оставляет больше информации, есть ощущение, что в данной задаче подойдет лучше | 0.7| 0.666| | |
|+ avg+max pooling вместо maxpool на последнем cnn слое| так делали в LCNN, правда в случае глубоких сетей | 0.765| 0.665| | |
|+ avg pooling вместо всех pool слоев| если помогло на последнем слое, может лучше на всех? | 0.763| 0.672| границы lr подобраны благодаря lr range test-у с учетом тестового множества|![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/Loss__Mean_loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/lr_range_test_mfm_avg_sgd_wd_5e-4_linear.png)|
|+ нормализация эмбедингов (после первого fc слоя) без dropout| на пути к L-softmax | 0.756| 0.643| политика lr OneCycle, но эксперимент с выбором границ lr согласно lr range тесту (max lr = 1) показал развал при lr > 0.3, многочисленные эксперименты с lr range тестом при разных инициализациях показывал то же самое, поэтому выбор был сделан на основе анализа процесса обучения. поведение странное и показывает, что lr range тест помогает выбрать политику для одного локального минимума, но в процессе обучения сеть сходится к другому, где возможно придется использовать дургие параметры lr. Нормализация усложняет процесс обучения, поэтому качество на train меньше, чем без| |
|+ нормализация эмбедингов (после первого fc слоя) без dropout + параметр s (s=2), отвечающий за размер гиперсферы| из АМ-softmax, ограничения остались, но не такие строгие |0.729|0.652| Еще один анализ lr range test: максимум lr=1, но политика только на понижение lr до 1e-5 дала положительный эффект без развала, вероятно, начало сразу с максимально возможного lr дает возможность не свалиться в ближайший локальный минимум мб| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_norm_no_dp/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_norm_no_dp/LR.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_norm_no_dp/Loss_%7BMean%20loss%7D.svg)|
| L-softmax, margin = 2 + Dropout 0.2| Рекомендуется на закрытых задачах [Статья](https://arxiv.org/pdf/1612.02295.pdf)| 0.75| 0.61| Обучается только с использованием параметра lambda, который понижается в диапазоне от 300 до 3, размер батча 64| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lsoftmax_m2_dp02_beta3/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lsoftmax_m2_dp02_beta3/LR.svg)|
| L-softmax, margin = 4 + Dropout 0.2| Судя по оригинальной статье дает наилучший результат| 0.65| 0.55| lambda от 300 до 6, размер батча 64 | ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lsoftmax_m4_dp02_beta6/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lsoftmax_m4_dp02_beta6/Loss_%7BMean%20loss%7D.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lsoftmax_m4_dp02_beta6/LR.svg)|
|CNN_MFM softmax + Mixup augmentation | часто слышала, никогда не пробовала, хочется проверить | 0.689| 0.645| Заметно меньше разница в качестве на train и test, но при этом модели сложнее учиться на таких данных, что подтверждают показатели качества и показатели loss для батча | ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_mixup/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_mixup/LR.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_mixup/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_mixup/Loss_%7BMean%20loss%7D.svg)|
| + увеличение числа фильтров до [32, 64, 128]| ощущение, что предыдущие эксперименты не дают прироста, потому что не хвататет параметров | 0.8| 0.7| | ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/cnn_mfm_wide/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/cnn_mfm_wide/LR.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/cnn_mfm_wide/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/cnn_mfm_wide/Loss_%7BMean%20loss%7D.svg)|

## Альтернативные архитектуры
В качестве альтернативной архитектуры с большим числом параметров рассматривались ResNet:
### ResNet18 (11M)
| Модификации | Мотивация| Train Accuracy | Test Accuracy | Комментарий | Графики(Accuracy&Mean_loss)|
|--------------|--------------|----------------|---------------|---------------|----|
| orig ResNet18| Baseline|     0.99       |      0.388    | constant lr = 0.01, 100 epochs, batch_size = 256 ||
| Аугментация: padding + random crop, random horizontal flip       | |    0.99      |      0.485    | 200 эпох. Явные признаки переобучения| |
| OneCycleLR       | исходя из результатов для CNN|    0.99      |      0.53    | 200 эпох. Явные признаки переобучения| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_onecycle/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_onecycle/Loss_%7BMean%20loss%7D.svg)|
| dropout 0.5       |исходя из результатов для CNN|     0.99      |      0.559    | 300 epochs. Не смотря на признаки переобучения сеть продолжает учиться на маленьких lr, те выбор максимального lr неверный, нужен 5e-2|![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_dp/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_dp/Loss_%7BMean%20loss%7D.svg)|
| dropout 0.7  и корректный диапазон lr     |для борьбы с переобучением|     0.99      |      0.537    | 300 epochs. Переобучение| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_dp_07/Accuracy_acc(1).svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet_dp_07/Loss_%7BMean%20loss%7D.svg)|
| Инициализация сетью, обученной на ImageNet      |Сети, обученнные на таком большом корпусе как ImageNet могут выступать хорошим приближением и использоваться для инициализации|     0.997     |      0.827    |  FC слой замораживался на 10 эпох. lr=1e-3 c понижением в 10 раз каждые 50 эпох | ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_pretrained/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_pretrained/Loss_batch%20loss.svg)|
| Инициализация сетью ResNet34, обученной на ImageNet      |ResNet34 показывает лучшие результаты + опыт из другой области|    0.999    |         | 0.8 | |

Первые эксперименты с ResNet показывают сильное переобучение, поэтому есть идея попробовать с меньшим количеством параметров, а именно сократить количество фильтров на сверточных слоях. Кроме того, кажется неразумным использовать свертку с ядром 7 для таких маленьких картинок, а также пулинг-слой. Вместо модификаций ResNet18 была рассмотрена ResNet (0.27M параметров) из оригинальной работы (https://arxiv.org/pdf/1512.03385.pdf), предложенная для CIFAR10, а также модифицированная в работе Wide Residual Network (https://arxiv.org/pdf/1605.07146v4.pdf)
Сеть отличается первым сверточным слоем, отсутствием пулинг-слоя и меньшим числом блоков сверточных слоев.

| Модификации | Мотивация| Train Accuracy | Test Accuracy | Комментарий | Графики(Accuracy&Mean_loss)|
|--------------|--------------|----------------|---------------|---------------|----|
| Аугментация: padding + random crop, random horizontal flip + OneCycle     | исходя из предущих результатов |0.682|    0.58      |    200 эпох, увеличенный размер батча 512 | ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_512/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_512/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_512/LR(1).svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_512/Loss_%7BMean%20loss%7D.svg)|
| Размер батча 64 | |0.835|    0.674      |    200 эпох| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_64/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_64/Loss_%7BMean%20loss%7D.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_64/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wideresnet_k1_64/LR.svg)|
| увеличение количества фильтров wide=4 (4,3M) |Рассмотренным архитектурам не хватает количества параметров для обучения| 0.999|0.751||![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64/Loss_%7BMean%20loss%7D.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64/LR.svg)|
| + lsoftmax (margin = 2) |в оригинальной работе по lsoftmax близкая архитектура| 0.95| 0.73| |![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64_lsoftmax_b2/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64_lsoftmax_b2/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/wide_resnet_k4_64_lsoftmax_b2/Loss_%7BMean%20loss%7D.svg)|
| wide = 6 (9.6M) + lsoftmax (margin = 2) || 0.959| 0.745| ||
| ResNet18 c ядром первой свертки 3 и без pooling слоя (11.2М) | увеличение глубины или ширины WideResNet приводит к большему количеству параметром чем ResNet18, кажется разумных внести модификации уже в нее| 0.996| 0.748| |![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18/LR.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18/Loss_%7BMean%20loss%7D.svg)|
| ResNet18  + mixup || 0.997| 0.768| 200 эпох, но судя по графикам надо дать еще поучиться|![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_200/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_200/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_200/Loss_%7BMean%20loss%7D.svg)|
| ResNet18  + mixup 300 эпох|| 0.999| 0.777||![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_300/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_300/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixup_300/Loss_%7BMean%20loss%7D.svg)|
| + mixed max+avg pool с обучаемым параметром| [Статья](https://chl260.github.io/PDF/Lee_PAMI17.pdf) |0.999| 0.767| |![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixed_pooling/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixed_pooling/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_mixed_pooling/Loss_%7BMean%20loss%7D.svg)|
| ResNet18  + lsoftmax || 0.959| 0.739| не дает ожидаемого прироста в качестве| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_lsoftmax/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_lsoftmax/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_lsoftmax/Loss_%7BMean%20loss%7D.svg)|
| ResNet18  + amsoftmax || 0.999 | 0.733| Аналогично, при этом полученный результат лучше, чем в [Статья](https://www.researchgate.net/publication/337965553_A_New_Loss_Function_for_CNN_Classifier_Based_on_Predefined_Evenly-Distributed_Class_Centroids)|![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_amsoftmax/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_amsoftmax/Loss_batch%20loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/resnet18_amsoftmax/Loss_%7BMean%20loss%7D.svg)|

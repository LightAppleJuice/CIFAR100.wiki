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
| Аугментация v1: padding + random crop, random horizontal flip, 200 epochs | Сеть быстро переобучается,аугментация из базовых примеров |     0.663      |      0.515    | качество на тестовом множетсве выросло, сходится значительно дольше (количество эпох увеличено), переобучение есть| |
| Аугментация v2: только fancyPCA | идея посмотреть в сторону других аугментаций. Аугментация аналогична работе ImageNet Classification with Deep Convolutional Neural Networks, но PCA проводится для картинки, а не для обучающего множества.|     0.718      |      0.485 | Довольно быстро начинает переобучаться| |
| + SGD weight decay=1e-4     | с целью избежать переобучения |     -      |     -    | не дало заметного эффекта| |
| + Dropout перед последним линейным слоем     | с целью избежать переобучения|     0.6193      |      0.542    | помогло, но долго обучается, можно добиться лучшего результата на большем количестве эпох| |
| + BatchNorm после каждого conv | попытки добиться сходимости побыстрее|     0.658      |      0.576    | помогло, но не сильно| |
| + SGD nesterov 0.9 | для ускорения обучения |     0.688      |      0.593    | помогло, но тоже не сильно| |
| + lr policy: lr*0.1 каждые 150 эпох , всего 400 эпох  | предыдущие эксперименты |     0.699      |      0.608    | заметно улучшение после однократного понижения lr, после второго эффекта не видно| |
|lr = 0.01, *0.1 после 80, 120, 160 эпохи, всего 300 |Предыдущий экспермент показал улучшение качества после уменьшения lr, возможно слишком поздно, https://arxiv.org/pdf/1708.04552.pdf|0.65|0.61 | | |
|lr: ReduceLROnPlateau, 300 эпох |попытки найти оптимальную политику|0.6589|0.593|уменьшение lr на 159 (1.0e-03) и 224 (1.0e-04). Не лучше фиксированных точек понижения lr| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lr_reduce_on_plateau/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/lr_reduce_on_plateau/Loss_%7BMean%20loss%7D.svg)|
|MAxFeatureMap активация для предпоследнего линейного слоя, Dropout 0.5, lr = 0.1, *0.1 после 80, 120, 160 эпохи, всего 300| Maxout сети на этой задаче показываютулучшение + собственный опыт| 0.698 | 0.633 | Прирост качества может быть обусловлен в том числе увеличением количества параметров из-за MFM (стало 502,628) |![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_linear/Accuracy_acc_mfm_lin.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_linear/Loss__Mean_loss_mfm_lin.svg)|
|MFM c уменьшенным линейным слоем (размер эмбеддингов уменьшился с 200 до 100)| для чистоты эксперимента | 0.68 | 0.618| прирост на 0.008 в качестве относительно аналогичного теста без mfm| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Loss__Mean_loss.svg)| 
|MFM c уменьшенным линейным слоем + MFM для конволюционных слоев | прирост качества эксперименте с MFM на линейном слое | 0.719 | 0.635| Аналогичное качество при меньшем количестве параметров (359,260), чем с MFM на линейном слое при исходном размере эмбедингов (200), однако качество на обучающем множестве выше. Начальный lr = 0.01.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear_small/Loss__Mean_loss.svg)| 
|MFM для линейного и конволюционных слоев, размер эмбеддингов 200 | сеть с большим размеров эмбеддингов показала лучший результат | 0.776| 0.65| кол-во параметров (526,260). Начальный lr = 0.01.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_conv_linear/Loss__Mean_loss.svg)| 
|OneCycleLR policy + dropout 0.7 | https://arxiv.org/pdf/1708.07120.pdf демонстрирует прирост на cifar-10 | 0.798| 0.652| Диапазон значений lr был подобран c помощью lr range test как минимальное и максимальное значение, на котором наблюдается снижение loss-а (1e-5 - 1e-2), всего 500 эпох| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/Loss__Mean_loss.svg) ![LR](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr/LR.svg)| 
| | В оригинальной статье говорится о супер сходимости и на Cifar-10 получается получить более высокое качество на более ранних эпохах. Дополнительно уточнены границы LR. Диапазон значений lr (1e-5 - 2e-2), 300 эпох|0.757| 0.657| Судя по графикам видно, что loss начинает увеличиваться немного в близи lr = 2e-2, можно сделать меньше в следующих экспериментах, доп эксперименты показали, что при lr < 1e-5 качество на тесте уже не повышается, так что эта граница оптимальна, что согласуется с lr range тестом.| ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr_300/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/one_cycle_lr_300/Loss__Mean_loss_.svg) | 
|+ avg pooling вместо maxpool на последнем cnn слое| avg pooling представляет собой более 'мягкий' вариант пулирования, и оставляет больше информации, есть ощущение, что в данной задаче подойдет лучше | 0.7| 0.666| | |
|+ avg+max pooling вместо maxpool на последнем cnn слое| так делали в LCNN, правда в случае глубоких сетей | 0.765| 0.665| | |
|+ avg pooling вместо всех pool слоев| если помогло на последнем слое, может лучше на всех? | 0.763| 0.672| границы lr подобраны благодаря lr range test-у с учетом тестового множества|![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/Accuracy_acc.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/Loss__Mean_loss.svg) ![](https://github.com/LightAppleJuice/CIFAR100/blob/master/images/mfm_avg_pool/lr_range_test_mfm_avg_sgd_wd_5e-4_linear.png)|
|+ glob avg pooling |  | ?| ?| | |
|+ нормализация эмбедингов (после первого fc слоя)| на пути к L-softmax | ?| ?| | |
| L-softmax |  | ?| ?| | |
| A softmax |  | ?| ?| | |
| AM softmax |  | ?| ?| | | 
| D softmax |  | ?| ?| | |
|+ Muxup augmentation |  | ?| ?| | |


## Альтернативные архитектуры
В качестве альтернативной архитектуры с большим числом параметров рассматривалась ResNet18
| Параметры модели | Кол-во параметров | Train Accuracy | Test Accuracy | Детали |
|--------------|----------------|----------------|---------------|---------------|
| orig ResNet18| 11 192,244|     0.99       |      0.388    | constant lr = 0.01, 100 epochs, batch_size = 256 |

| Модификации | Train Accuracy | Test Accuracy | Детали |
|--------------|----------------|---------------|---------------|
| Аугментация: padding + random crop, random horizontal flip       |     0.99      |      0.485    | 200 epochs |

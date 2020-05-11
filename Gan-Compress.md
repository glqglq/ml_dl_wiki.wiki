# [CVPR-2020]GAN Compression: Efficient Architectures for Interactive Conditional GANs
- Motivation：
  - 领域存在问题：
    - cGAN比CNN的计算复杂度高1-2个数量级，边缘设备受限，难以部署到边缘设备
    - 由于GAN的难以训练（训练不稳定，特别是unpaired）、结构与CNN不同，所以不能将CNN的压缩方法直接拿过来。
  - 现有方法存在的问题：
    - CycleGAN剪枝：直接修改GAN算法，只适用于CycleGAN。
    - unConditional GAN知识蒸馏：只适用于unConditional GAN。
    - 每层减少一定比例通道方法进行GAN学生网络结构设计效果不好。
    - 对cGAN分解卷积核效果不好，图像效果差。对于Resnet作为生成器，resblock可以无损分解，上采样层就不能。
- Method：
  - unpaired training变为paired training：将教师网络生成的图视为groud-truth数据，unpaired数据变为paired数据，使得训练更加稳定，结果更佳。
  - 学生网络使用教师网络的D。
  - 中间层知识蒸馏：G的输出是图片，其中没有太多有效信息，遂不能使用逻辑层蒸馏。使用Fitnets方法学习中间层。
  - 搜索问题建模：各层channel的候选数为8的倍数，st MAC小于某值。
  - 搜索结构：训练once-for-all网络，参数共享，每轮训练都取一种网络结构训练。前几个channel梯度更新频繁，所以他们是较重要的参数。接下来eval所有结构的网络既可。

# Compressing GANs using Knowledge Distillation
- Motivation：
  - 领域存在问题：
    - GAN计算、存储复杂度高，边缘设备受限，难以部署到边缘设备。
    - GAN过参数化
- Method：
  - MSE损失，使得学生网络的G的输出近似教师网络的G的输出。

# [ICCV-2019]Co-Evolutionary Compression for Unpaired Image Translation
- Motivation：
  - 领域存在问题：
    - cGAN比CNN的计算复杂度高1-2个数量级，边缘设备受限，难以部署到边缘设备。
  - 现有方法存在问题：
    - 现有压缩方法难以运用到GAN。
      - gan的判别器在推理时丢弃
      - 生成器输出维度高，难以判定好坏
    - 直接用学生网络G输出近似教师网络G输出的缺点：
      - 难以进行风格迁移，难以衡量风格差异。比如，一个“斑马”，不管是有5条还是8条白色条纹，都可以看成是成功的风格迁移
- Method：
  - 最小化教师、学生生成器经过教师判别器的输出loss：判别器有很强的domain判别能力，测量教师、学生生成图像的差异。
  ![](https://user-images.githubusercontent.com/11147163/81472993-575bb400-922e-11ea-9c5a-fc1ce904f73e.png)
  - 最小化循环一致性loss：
  ![](https://user-images.githubusercontent.com/11147163/81473013-807c4480-922e-11ea-85ff-26336d09066f.png)
  - 同时压缩cyclegan里的两个G：对于两个的图像域互相转换，两个生成器一般有相同的网络结构和参数量，如果只优化其中一个生成器会导致网络训练过程不稳定，所以提出同时优化两个生成器，这样也可以节省计算时间和资源。
  ![](https://user-images.githubusercontent.com/11147163/81473558-db636b00-9231-11ea-9a4c-fdf4628cc9a3.png)
  - 使用遗传算法来挑选G：
    - 适应度公式（卷积核重要性评估）：对网络进行二值编码，一个G被编码成一个二值编码串，每一位就是网络的每一个通道，值为0即吧这个通道去除。
    ![](https://user-images.githubusercontent.com/11147163/81475006-eae7b180-923b-11ea-8d12-19a40fe37333.png)
    ![](https://user-images.githubusercontent.com/11147163/81475295-cee50f80-923d-11ea-938a-5667b2b62a30.png)
    - 算法：通过适应度公式来找到种群（模型结构集合）中最高适应值的个体（模型结构），然后将G1、G2中最优秀的个体进行交换，再进行训练，以此迭代。
    ![](https://user-images.githubusercontent.com/11147163/81475498-3780bc00-923f-11ea-992f-a2f8365cf011.png)


# [AAAI-2020]Distilling portable Generative Adversarial Networks for Image Translation
- Motivation：
  - 领域存在问题：
    - cGAN比CNN的计算复杂度高1-2个数量级，边缘设备受限，难以部署到边缘设备。
  - 现有方法存在问题：
    - 现有压缩方法难以运用到GAN。
      - 参数量大，难以检测判定冗余。
      - 无监督，没有ground truth的样本。
      - 由G和D组成，训练loss的min-max来优化模型。
    - Compressing Gans using KD：
      - 只针对noise-image问题。
      - 没有进行D蒸馏，GAN由G和D组成，该方法没考虑D。
      - MSE丢失高频内容（high-frequency content），使得图像纹理超光滑（oversmooth textures.）。
    - 剪枝量化：需要硬件加速。
    - 蒸馏：适用于分类，gan压缩需要重新设计。
- Method：
  - 用判别器来抽取教师、学生网络的特征，将抽取出的特征输入L2损失：判别器能捕捉到目标域的manifold，这相比于直接学习G生成的图像，更像学习soft target，当然也要考虑hard target。

  ![](https://user-images.githubusercontent.com/11147163/81527759-b84dce00-938d-11ea-922f-240d1605e134.png)
  ![](https://user-images.githubusercontent.com/11147163/81527551-280f8900-938d-11ea-9145-981717ce4561.png)
  ![](https://user-images.githubusercontent.com/11147163/81527796-c996da80-938d-11ea-8518-3c6fb999befe.png)
  - 教师G生成的图片作为真实图片，用Triplet Loss来训练学生D：

  ![](https://user-images.githubusercontent.com/11147163/81528635-bdac1800-938f-11ea-9c2d-e5167056bea8.png)
  ![](https://user-images.githubusercontent.com/11147163/81528676-d6b4c900-938f-11ea-91fa-93928f966fdf.png)
  - 整体损失：
  ![](https://user-images.githubusercontent.com/11147163/81529231-fc8e9d80-9390-11ea-9f4b-b2271e57b912.png)
  ![](https://user-images.githubusercontent.com/11147163/81529284-247e0100-9391-11ea-999d-ddb6ab2ef9b3.png)
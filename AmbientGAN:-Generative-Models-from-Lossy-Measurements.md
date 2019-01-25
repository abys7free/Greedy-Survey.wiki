# Resources
* [paper](https://openreview.net/forum?id=Hy7fDog0b)

# Abstract

#### 문제의식
> Current techniques for training generative models require access to fully-observed samples.<br />
> It is expensive or even impossible to obtain **fully-observed** samples, but economical to obtain **partial, noisy observations**.<br />
> We show that **the true underlying distribution can be provably recovered** even in the presence of per-sample information loss for a class of measurement models. <br />
> We call this **AmbientGAN**.


# 1. Introduction

* GAN에 대한 일반적인 설명이 나옵니다.
* train을 위해서는 large number of fully-observed samples 이 필요하다.
* 어떤 분야에서는 samples의 획득 비용이 너무 높거나 실용적이지 않은 경우가 있다.(many sensing and tomography problems, MRI, CT Scan)
* 그런데 처음부터 sensing이 비싸다면? 어떻게 훈련이 가능할 정도로 데이터를 모을 수 있을 것인가?

> This work solves this chicken-and-egg problem by **training** a generative model **directly from noisy or incomplete samples**. <br />
> We show that our observations can be even projections or more general measurements of different types and **the unknown distribution is still provably recoverable**.
> A critical assumption for our framework and theory to work is that **the measurement process** is known and satisfies certain technical conditions.

* The idea is simple: rather than distinguish a real image from a generated image as in a traditional GAN, our discriminator must **distinguish a real measurement** from **a simulated measurement of a generated image**.  

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/training.PNG?raw=true" width="100%" height="100%">
  
# 2. Related Work

* Our work is also closely related to [Gadelha et al. (2016)] where the authors create 3D object shapes from a dataset of 2D projections. We note that their setup is a special case of the AmbientGAN framework where the measurement process creates 2D projections using weighted sums of voxel occupancies.


# 3. Notation and our approach

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/notation.PNG?raw=true" width="100%" height="100%"><br />
\* 출처: https://ml-dnn.tistory.com/9#2-1-Notation

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/notation_paper.PNG?raw=true" width="100%" height="100%"><br />


# 4. Measurement Models

* Block-Pixels: 확률 p에 따라 독립적으로 각각의 픽셀 값이 0
* Convolve+Noise: k를 convolution kernel 이라고 하고, <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/noise_distribution.PNG?raw=true" width="10%" height="10%"> 이라고 하면, <br />
&nbsp;**measurements**는 <br />
&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/measurement_f.PNG?raw=true" width="20%" height="20%">
* Block-Patch: 임의로 선정된 k x k patch가 0으로 설정.
* Keep-Patch: 임의로 선정된 k x k patch 바깥의 값들이 0으로 설정.
* Extract-Patch: 임의로 선정된 k x k patch가 추출됨.
* Pad-Rotate-Project: 4면을 모두 패딩하고 회전을 시킴.
* Pad-Rotate-Project-세타: 위와 같은데 대신 회전각을 정해줌.
* Gaussian-Projection: random Gaussian vector로 project함.

# 5. Theoretical Result

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/theoretical_0.PNG?raw=true" width="100%" height="100%"><br />
<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/theoretical_1.PNG?raw=true" width="100%" height="100%">

# 6. Datasets and Model Architectures

* **MNIST**, **CelebA**, **CIFAR-10**
* MNIST: <br/>
&nbsp; first model- conditional DCGAN, second model- unconditional Wasserstein GAN with gradient penalty.
* celebA: <br/>
&nbsp; unconditional DCGAN
* CIFAR-10: <br />
&nbsp; Auxiliary Classifier Wasserstein GAN with gradient penalty(ACWGANGP)


# 7. BASELINES

* "ignore" baseline: A crude baseline is to **ignore that any measurement happened at all**.
* "stronger" baseline: If the measurement functions <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/f_theta.PNG?raw=true" width="3%" height="3%"> were invertible, and we observed <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/theta_i.PNG?raw=true" width="3%" height="3%"> for each measurement y_i in our dataset, we could just invert the functions to objain full-samples <br />
&nbsp;<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/invert.PNG?raw=true" width="20%" height="20%"><br/>
1) We may not observe <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/invert.PNG?raw=true" width="20%" height="20%">
2) Functions may not be invertible.

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_0.PNG?raw=true" width="100%" height="100%">


<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_1.PNG?raw=true" width="100%" height="100%">


# 8. Qualitative Results

자세한 설명은 논문으로 대체하겠습니다.
<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_2.PNG?raw=true" width="100%" height="100%">

# 9. Quantitative Results

자세한 설명은 논문으로 대체하겠습니다.
<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_3.PNG?raw=true" width="100%" height="100%">



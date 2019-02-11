# Resources
* [arXiv](https://arxiv.org/abs/1710.10196)

# Abstract

* GAN 모델을 학습하는 새로운 방법론을 제시하였다.
    - Generator와 Discriminator를 점진적으로 성장시키는 것이다:<br />
    low resolution으로 시작하여서, 새로운 레이어를 더하는데 이 레이어는 학습이 진행됨에 따라서 매우 세세한 부분까지 모델한다.

* 이 방법은 학습 속도를 높이고 그것을 엄청하나게 안정화하였다. 그러면서도 전례없는 quality의 이미지를 생성해냈다.

* 생성된 이미지의 variation을 높이는 간단한 방법을 제안하였고, unsupervised CIFAR 10에서 8.80의 inception score를 달성하였다.

* 불건전한 generator와 discriminator 간의 경쟁을 막기 위한 몇가지의 implementation details을 describe했다.

* GAN results를 quality와 variation 측면에서 evaluating 하기 위한 새로운 metric을 제안하였다.


# 1. Introduction

* 최근 high-dimensional data distributions에서 novel samples을 생성하는 접근법에는 Variational autoencoders(VAE)와 Generative adversarial networks(GAN)이 두드러진다.

### strengths and weeknesses
* Autoregressive models: <br />
    - S: sharp images <br />
    - W: slow to evaluate and do not have latent representations.<br />

* VAEs: <br />
    - S: easy to train <br />
    - W: blurry

- VAEs: <br />
    - S: sharp images <br />
    - W: only in fairly small resolutions, somewhat limited variation and unstable training.

- training distribution과 generated distribution의 거리를 측정하면, 상당한 겹침이 있지 않는 이상 random한 방향으로 gradients가 향할 것이다.

### distance metric에 대한 discussion이 상당하다.
- Jensen-Shannon divergence, least squares, absolute deviation with margin, Wasserstein distance.
- 우리의 contributions은 이런 discussion에 대체로 일치한다. 주로 개선된 Wasserstein loss를 사용하지만 least-squares loss도로 실험한다.

### 고해상도 이미지 생성의 어려움

- Discriminator가 판별하기 쉽다.
- memory 문제 때문에 smaller minibatches를 사용할 수밖에 없다.(training stability를 compromise한다.)
    - 우리의 핵심 insight는 저해상도 이미지부터 시작해서 고해상도의 디테일을 만들어내는 새로운 레이어를 추가하는 것이다.
    - 이는 training 속도를 높이고, 고해상도에서 stability를 증가시킨다.

### Quality? Variation?

- 통념은 Quality와 Variation은 tradeoff 관계에 있다는 것이다. 하지만 이는 도전 받고 있다.
- 우리는 Variation을 높이기 위한 방법을 뒤에서 설명할 것이다.
- 그리고 quality와 variation을 평가하기 위한 metric을 제안할 것이다.

### initialization

- 네트워크 initialization에서의 미묘한 수정에 대해서 논할 것이다.
- mode collapses가 매우 빨리 나타나는 것을 관찰했다. 이는 Discriminator가 overshoots 하여서 gradients가 exaggerate될 때 일어난다. 그리고 이는 양 네트워크에서 signal magnitudes가 상승된 곳에서  unhealthy competition을 일으킨다.
- 우리는 그래서 이를 막기 위한 mechanism을 제안한다.

# 2. Progressive Growing of GANs

structure img

- 우리의 주요 공현은 저해상도 이미지부터 점진적으로 학습을 한다는 것이다.
- 이는 처음에 이미지의 large-scale structure를 찾고 increasingly finer scale detail로 attention을 옮긴다는 것이다. (동시에 배우는 것 대신에)

figure2 img

- 우리는 서로의 미러 이미지이고 동시에 성장하는 Generator와 Discriminator networks를 사용한다.
- 모든 레이어는 trainable하다.
- 새로운 layers가 추가되면 우리는 그것이 smoothly fade in 되도록 한다.
    - 이미 잘 훈련된 저해상도 layers에 갑작스러운 충격을 주지 않도록 하기 위함이다.
- 


amples**. <br />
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



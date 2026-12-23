# Resampling and upscaler artifacts: second-wave detector specs

> Status: draft written by a helper on 2026-12-23. The lead sampled it but has not checked it line by line. Sources are from memory and unconfirmed. Worked numbers were done by hand and have not been run. Thresholds marked as a guess need calibration. Check a formula against its source before writing code from it.

This note specifies five methods: resampling traces, jagged edges, correlated noise, render noise, and comparison with a reference image.

Labels: **[derived]** is worked out here, **[paper]** is recalled from published work, **[guess]** is my own choice and needs calibration. No source here has been checked online.

Shared symbols:

```text
y[r,c]    grey value at row r, column c, on a 0 to 255 scale
H, W      image height and width in pixels
σ         standard deviation of the noise, in grey levels
E[·]      expected value (long-run average)
Var(·)    variance, the mean squared distance from the average
f         spatial frequency in cycles per pixel, at most ½
```

White noise means noise where every pixel is independent of its neighbours.

## 1. Resampling traces

### What it detects

That an image was enlarged, shrunk or rotated by interpolation, and by what factor.

### The math

Step 1. Interpolation computes each new pixel as a weighted sum of old ones. Let x[n] be the old row, z the scale factor, and w the interpolation kernel:

```text
y(t) = Σ_n w(t − n)·x[n]        output pixel m sits at t = m/z
```

Treat the old pixels, minus their local mean, as independent with variance v:

```text
Var( y(t) ) = v·Σ_n w(t − n)²
```

Moving t by 1 only relabels n, so this variance repeats with period 1 in t. That is z output pixels. Differences of y are also weighted sums of x, so their variance repeats in the same way. **[derived]**

Step 2. Take the second difference, which removes smooth content:

```text
D[m] = 2y[m] − y[m−1] − y[m+1]
```

For linear interpolation with a whole-number z, let τ = 1/z. Between old samples y is a straight line, so D = 0. At an old sample x[n], the neighbours are (1−τ)x[n] + τx[n±1]:

```text
D = 2x[n] − 2(1−τ)x[n] − τx[n−1] − τx[n+1]
  = τ·( 2x[n] − x[n−1] − x[n+1] )
Var(D) = τ²·(4 + 1 + 1)·v = 6v/z²
```

For z = 2 the variance alternates between 1.5v and 0.

Step 3. Read the period. Average |D| down each column to get p[c], subtract its mean, and take the Fourier power at each f. A peak appears at 1/z, folded into 0 to ½:

```text
f_peak = | 1/z − round(1/z) |
```

Folding makes the answer ambiguous: z = 3 gives 1/3, and z = 1.5 gives 2/3, which also folds to 1/3. Call it a detection when the peak exceeds 20 times the median power. **[guess]** For noise, power is roughly exponential with median 0.693 times its mean. The chance per bin is e^(−20·0.693) ≈ 10⁻⁶.

Step 4. The spectrum signature settles the ambiguity. For whole z, first insert z − 1 zeros between samples to get u:

```text
U(f) = Σ_n x[n]·e^(−i2πf·zn) = X(z·f)
Y(f) = K(f)·X(z·f)              K = kernel spectrum
```

X has period 1, so X(zf) has period 1/z. The scene is squeezed below ½/z, with copies centred on multiples of 1/z, the old sampling rate. A good kernel suppresses the copies, leaving an empty high band. A poor kernel, or a learned upscaler with uneven overlap, leaves peaks at 1/z. If the power drops to the noise floor above a frequency f₀, then:

```text
ẑ = ½ / f₀
```

### Worked example

Old row 4, 8, 2, 6 enlarged by 2:

```text
y:    4  6  8  5  2  4  6
D:       0  5  0 −5  0
check at 8:  ½·(2·8 − 4 − 2) = 5
check at 2:  ½·(2·2 − 8 − 6) = −5
|D| minus its mean of 2:  −2  3 −2  3 −2
sum with signs − + − + −:  2 + 3 + 2 + 3 + 2 = 12
```

All terms add with the same sign, so the peak is at f = ½ and z = 2.

### Assumptions and failures

- The image has noise or fine texture. In flat areas D is 0 everywhere and nothing is detected.
- The kernel's squared weights vary with position. For an ideal sinc kernel they always add to 1, so the periodic trace vanishes. Long Lanczos kernels come close. Use the empty band then.
- No later JPEG. Its grid adds peaks at multiples of ⅛, which hide z = 2, 4 and 8. Check the block detector first.
- An empty high band can also come from lens blur or denoising. It suggests an upscale only together with a periodic peak.

### Synthetic test

Plant white noise, σ = 10, mean 128, 256×256. Enlarge the width only, by 2, linearly. Keep floats.

- Expected: peak at f = 0.5, within 1/W. That is one frequency bin.
- Expected p on old-sample columns: 0.798·√1.5·10 = 9.77, since a normal value has mean absolute value 0.798 times its standard deviation. Tolerance ±0.15, about five standard errors. Other columns read 0.
- With z = 1.5: peak at 1/3 within 1/W.
- Control: the original noise shows no peak.

### Cost

About 10 operations per pixel for both directions. The full 2D Fourier transform costs roughly 5·log₂(H·W), about 90 per pixel at 512×512.

### Recommendation

**Build in wave two.** The periodicity test is cheap and exact on planted data. Treat learned upscalers as **later**, since their traces vary by model.

### Sources

- A. C. Popescu, H. Farid, "Exposing digital forgeries by detecting traces of resampling", IEEE Transactions on Signal Processing, 2005. unconfirmed (not checked; the helper guard blocks web access)
- A. C. Gallagher, "Detection of linear and cubic interpolation in JPEG compressed images", Canadian Conference on Computer and Robot Vision, 2005. unconfirmed (not checked; the helper guard blocks web access)
- B. Mahdian, S. Saic, "Blind authentication using periodic properties of interpolation", IEEE Transactions on Information Forensics and Security, 2008. unconfirmed (not checked; the helper guard blocks web access)
- A. Odena, V. Dumoulin, C. Olah, "Deconvolution and checkerboard artifacts", Distill, 2016. unconfirmed (not checked; the helper guard blocks web access)

## 2. Aliasing and jagged edges

### What it detects

Staircase edges, caused by sampling a sharp edge once per pixel without averaging.

### The math

Step 1. Folding. The sampling theorem says samples fix a signal only if it has no content at or above ½ cycle per pixel. Take a wave at frequency f and any whole number j. At whole pixels n:

```text
cos(2π(f − j)n) = cos(2πfn − 2πjn) = cos(2πfn)
```

The two waves give identical samples. A too-fine pattern therefore appears at f_alias = |f − round(f)|. For f = 0.8 that is 0.2, a false pattern 5 pixels wide. The samples are identical, so one image alone cannot prove that folding happened. Edges are different, because we know a straight edge should be straight.

Step 2. Edge position per row. Take a straight, near-vertical edge from dark level I₀ on the left to bright level I₁ on the right. Over a window of K pixels:

```text
b̂[r] = Σ_c ( I₁ − y[r,c] )/( I₁ − I₀ )
```

Each dark pixel adds 1, each bright pixel adds 0, and a partly covered pixel adds its dark share. So b̂ is the edge position within the row, including fractions.

Step 3. Fit a line to b̂[r] over L rows and take the root mean square (RMS) of what is left. With proper averaging b̂ follows the line and the RMS is near 0. With one sample per pixel, b̂ is the true position rounded, so the error is uniform on −½ to ½:

```text
variance = ∫ t² dt from −½ to ½ = 1/12
RMS = 1/√12 = 0.289 pixel
```

If the edge moves 1/n pixel per row for a whole n, the error takes n evenly spaced values, and the variance is exactly:

```text
(n² − 1)/(12n²)
```

Step 4. Remove the noise share. Noise σ on each of K pixels gives b̂ a variance of Kσ²/(I₁ − I₀)²:

```text
J = √( max( 0, RMS² − K·σ²/(I₁ − I₀)² ) )
```

J is in pixels: 0 is smooth, 0.29 is a full staircase. **[derived]**

### Worked example

True position 4.125 + 0.25·r for r = 0 to 7, rounded:

```text
b̂ = 4 4 5 5 5 5 6 6
errors from the true line: −⅛ −⅜ +⅜ +⅛, repeated
variance = (2·0.015625 + 2·0.140625)/4 = 0.078125
formula with n = 4: 15/192 = 0.078125      RMS = 0.280
```

A fitted line absorbs a little of this on short edges:

```text
Σ(r − 3.5)·(b̂ − 5) = 12      Σ(r − 3.5)² = 42      Σ(b̂ − 5)² = 4
leftover = 4 − 12²/42 = 0.571
RMS = √(0.571/8) = 0.267
```

### Assumptions and failures

- The edge is straight. A curve leaves a smooth residual and raises J. Use short pieces, or check that the residual jumps.
- The piece covers at least two stairs, so L ≥ 2n. Otherwise the fit absorbs them and J is too low.
- The edge is not exactly vertical or horizontal. Those have no stairs, and J = 0 says nothing about quality.
- I₀ and I₁ are constant. Texture shifts b̂ and raises J.
- An enlarged jagged image has larger stairs. J then grows with the enlargement factor and can exceed 0.29.

### Synthetic test

Plant an edge with a slope of 0.1 pixel per row, levels 50 and 200, and L = 40.

- One sample per pixel: J = 0.283 ± 0.01. The exact variance gives 0.287, and the line fit lowers it to between 0.278 and 0.287, depending on where the stairs start.
- Averaged over 16×16 subsamples: J < 0.02, because position is then rounded to at most 1/16 pixel, and 0.289/16 = 0.018.
- With noise σ = 2 and K = 7: J = 0.283 ± 0.02 for the first case and J < 0.05 for the second. The noise share is 7·4/150² = 0.0012, known only to about 23% from 40 rows. Three such errors plus 0.018² give J = 0.034.

### Cost

About 15 operations per pixel to find edges, plus a small amount on the few edge pieces.

### Recommendation

**Build the jagged-edge measure in wave two.** It has a clear unit and a known maximum. **Skip** a general folding detector, since one image cannot decide it.

### Sources

- C. E. Shannon, "Communication in the presence of noise", Proceedings of the IRE, 1949. unconfirmed (not checked; the helper guard blocks web access)
- F. C. Crow, "The aliasing problem in computer-generated shaded images", Communications of the ACM, 1977. unconfirmed (not checked; the helper guard blocks web access)
- P. D. Burns, "Slanted-edge MTF for digital camera and scanner analysis", IS&T PICS Conference, 2000. The use of this idea for jaggedness is mine. unconfirmed (not checked; the helper guard blocks web access)

## 3. Noise correlation after processing

### What it detects

Whether noise is fine grain or has been smeared into blotches, and how strong it really is.

### The math

Step 1. Autocovariance. Let m be zero-mean noise along a row. Its autocovariance compares it with a copy moved k pixels:

```text
A[k] = E[ m[t]·m[t+k] ]        ρ[k] = A[k]/A[0]
```

For white noise A[0] = σ² and all other values are 0. ρ is the autocorrelation function.

Step 2. Filter white noise n with weights h, so m[t] = Σᵢ h[i]·n[t−i]:

```text
A[k] = Σᵢ Σⱼ h[i]h[j]·E[ n[t−i]·n[t+k−j] ]
```

The expected value is σ² when j = i + k and 0 otherwise:

```text
A[k] = σ²·Σᵢ h[i]·h[i+k]
```

Step 3. The noise power spectrum is the Fourier sum of A:

```text
S(f) = Σ_k A[k]·e^(−i2πfk)
     = σ²·Σᵢ h[i]e^(i2πfi) · Σⱼ h[j]e^(−i2πfj)     using k = j − i
     = σ²·|H_f(f)|²
```

H_f is the filter's spectrum. White noise has the flat spectrum σ². Each process leaves its own shape:

- **Blur** lowers high frequencies.
- **Denoising** does this too, but by different amounts near edges and in flat areas. One spectrum per image is then only an average.
- **Demosaicing** fills in missing colour samples. An average of 4 neighbours has variance σ²/4, so the noise strength alternates every 2 pixels.
- **Upscaling** by z squeezes noise below ½/z.

Step 4. An effective noise level. Average B neighbouring pixels in a row:

```text
Var(mean) = (1/B²)·Σᵢ Σⱼ A[j−i]
          = (1/B)·Σ_{|k|<B} (1 − |k|/B)·A[k]
          → S(0)/B  for large B,   S(0) = Σ_k A[k]
```

White noise would give A[0]/B. So report two numbers:

```text
σ_pixel = √A[0]     spread of single pixels
σ_low   = √S(0)     white-noise level with the same large-area noise
κ = S(0)/A[0]       1 for white, above 1 for blotchy
```

In 2D, sum over both lags.

Step 5. Estimate from flat 64×64 patches. Fit a plane, subtract it, and average products at each lag up to K_L. The fit removes 3 of N = 4096 degrees of freedom, all at low frequency, so each lag is low by about 3·S(0)/N. Undo it:

```text
S(0) ≈ (sum of measured lags) / ( 1 − 3(2K_L + 1)²/N )
```

### Worked example

White noise with σ = 8 through the weights ¼, ½, ¼:

```text
A[0] = 64·(1/16 + 1/4 + 1/16) = 64·0.375  = 24
A[1] = 64·(1/8 + 1/8)         = 64·0.25   = 16
A[2] = 64·(1/16)              = 64·0.0625 = 4
S(0) = 24 + 2·(16 + 4) = 64
σ_pixel = 4.90     σ_low = 8.00     κ = 2.67
```

Averaging B = 4 pixels gives (24 + 2·¾·16 + 2·½·4)/4 = 13, a spread of 3.61. The pixel spread wrongly predicts 4.90/2 = 2.45. The large-area formula gives 8/2 = 4, approached as B grows.

A noise estimator based on neighbour differences reads even lower. The variance of (m[t+1] − m[t])/√2 is A[0] − A[1] = 8, a spread of 2.83. First-wave estimators of this type therefore under-report smeared noise.

### Assumptions and failures

- The patches are flat. Texture has its own correlation and raises κ.
- Correlation ends by lag K_L. If not, σ_low is too low. Raise K_L until ρ falls below 0.05. **[guess]**
- Noise has the same statistics everywhere. If not, report κ per brightness range or tile.
- The filter keeps the average, so H_f(0) = 1. Only then does σ_low recover the σ from before the blur.

### Synthetic test

Plant 512×512 white noise, σ = 8, filtered by ¼, ½, ¼ along rows and columns. Use K_L = 2.

- Expected σ_pixel = 8·0.375 = 3.00 ± 0.05. Smearing leaves about a quarter as many independent samples, for a relative error near 0.3%.
- Expected ρ[1] = 0.667 and ρ[2] = 0.167 along each axis, ± 0.02.
- Expected σ_low = 8.0 ± 0.3. It sums 25 noisy lags, so it varies more. The plane correction factor is 1 − 75/4096 = 0.982.
- Control: unfiltered noise gives κ = 1 ± 0.1.

### Cost

About (2K_L + 1)²/2 multiply-adds per flat pixel: 13 for K_L = 2, 85 for K_L = 6.

### Recommendation

**Build first in wave two.** Every noise level from the first wave can mislead without it.

### Sources

- N. Wiener, "Generalized harmonic analysis", Acta Mathematica, 1930, for the link between autocorrelation and spectrum. unconfirmed (not checked; the helper guard blocks web access)
- A. Papoulis, "Probability, Random Variables, and Stochastic Processes", McGraw-Hill. Edition and year not recalled. unconfirmed (not checked; the helper guard blocks web access)
- M. Lebrun, M. Colom, J.-M. Morel, "Multiscale image blind denoising", IEEE Transactions on Image Processing, 2015. unconfirmed (not checked; the helper guard blocks web access)

## 4. Render noise and fireflies

### What it detects

Grain from too few samples in a ray-traced render, and isolated bright pixels called fireflies.

### The math

Step 1. A path tracer estimates a pixel as the mean of N random samples Xᵢ, each with mean μ and variance s². For independent samples variances add:

```text
Var( (1/N)·Σ Xᵢ ) = (1/N²)·N·s² = s²/N        spread = s/√N
```

Four times the samples halves the grain.

Step 2. Why it depends on the signal. Suppose a sample finds a light with probability p and then returns G, otherwise 0:

```text
μ = pG        E[X²] = pG²
s² = pG² − p²G² = G²·p(1 − p) = μ(G − μ)
```

If p changes across the scene with G fixed and large, the variance grows like μ. If the light gets brighter with p fixed, it grows like μ². So a render has no single variance-versus-brightness curve, unlike a camera sensor. **[derived]**

Step 3. Fireflies. When p is tiny and G is large, most pixels miss the light. A single hit gives G/N, far above μ:

```text
P(at least one hit) = 1 − (1 − p)^N
```

Light is never negative, so a pixel can fall at most μ below the mean but can rise far above it. The outliers are one-sided.

Step 4. Measure this. For each pixel, subtract the median of its 8 neighbours to get e. In each tile, find the median absolute deviation (MAD), the median of |e − median(e)|. Multiply it by 1.4826 to get a spread ŝ, which matches the standard deviation for normal noise. Count:

```text
U = number of pixels with e > 6ŝ        V = number with e < −6ŝ
firefly density = (U − V)/(H·W)
one-sidedness   = (U − V)/(U + V)
```

Near +1 means fireflies. Near 0 means ordinary impulse noise. The limit 6 is a **[guess]**. Set a small minimum for ŝ, since it can be 0 in clean areas.

Step 5. If the renderer can save two independent halves a and b, each with N/2 samples:

```text
Var(a − b) = 2·s²/(N/2) = 4s²/N
Var( (a − b)/2 ) = s²/N
```

Half the difference has exactly the noise of the full image, with the scene removed.

### Worked example

p = 0.001, G = 1000, N = 64, so μ = 1:

```text
s² = 1·(1000 − 1) = 999
spread = √(999/64) = √15.61 = 3.95
P(at least one hit) = 1 − 0.999⁶⁴ = 1 − 0.938 = 0.062
value after one hit = 1000/64 = 15.6
```

So 94% of pixels read 0 and 6% read about 16 or more, although the true value is 1. At N = 256 the spread is √(999/256) = 1.98, half as much.

### Assumptions and failures

- Values are linear and unclipped. An 8-bit export caps fireflies at 255 and bends the variance law. Prefer float files.
- Samples are independent. Stratified or low-discrepancy sampling often falls faster than 1/N. A denoiser breaks the law completely.
- Fireflies are single pixels. A wide reconstruction filter spreads them into blobs, and the neighbour median rises. Use a larger window.
- Stars, sparks and small highlights look the same. Only a second render or a human can tell.

### Synthetic test

Fireflies: a 512×512 image at 0.2 with noise of spread 0.01. Add 1.0 to a random 0.2% of pixels, and record how many.

- Expected: U equals the recorded count within 1%, V = 0, one-sidedness 1. Normal noise passes 6ŝ about once in 10⁹ pixels, so only rare crowding causes misses.
- Control: half the impulses positive and half negative gives one-sidedness 0 ± 0.2. With about 524 impulses the random part is 1/√524 = 0.04.

Sample law: average N hit-or-miss samples with p = 0.25, for N = 16 and N = 64.

- Expected variance ratio: 4.0 ± 0.05. Each variance from 262,144 pixels has a relative error near 0.3%.

### Cost

About 35 operations per pixel: a median of 8 plus the tile statistics.

### Recommendation

**Build the firefly count in wave two.** It adds only a sign test to the impulse detector. Add the two-half measure **later**, when the tool accepts paired inputs.

### Sources

- J. T. Kajiya, "The rendering equation", SIGGRAPH, 1986. unconfirmed (not checked; the helper guard blocks web access)
- E. Veach, "Robust Monte Carlo methods for light transport simulation", PhD thesis, Stanford University, 1997. unconfirmed (not checked; the helper guard blocks web access)
- C. DeCoro, T. Weyrich, S. Rusinkiewicz, "Density-based outlier rejection in Monte Carlo rendering", Computer Graphics Forum, 2010. unconfirmed (not checked; the helper guard blocks web access)

## 5. Comparison with a reference image

### What it detects

How far a test image is from a known clean version, and what kind of error it has.

### The math

Let x be the reference, y the test image, N the pixel count, and e = y − x the residual.

Step 1. Split the mean squared error (MSE). Write e = ē + (e − ē), where ē is the mean:

```text
MSE = (1/N)·Σe² = ē² + 2ē·(1/N)·Σ(e − ē) + (1/N)·Σ(e − ē)²
    = ē² + Var(e)                 the middle sum is 0
```

So a brightness shift and random error can be reported separately.

Step 2. PSNR (peak signal-to-noise ratio) puts this on a log scale:

```text
PSNR = 10·log₁₀( 255²/MSE )   decibels (dB)
```

Step 3. SSIM (structural similarity) works in small windows. **[paper]** Let μ be window means, s² variances, and s_xy the covariance, the mean of (x − μ_x)(y − μ_y). It multiplies three comparisons, with C₃ = C₂/2:

```text
brightness = (2μ_xμ_y + C₁)/(μ_x² + μ_y² + C₁)
contrast   = (2s_x s_y + C₂)/(s_x² + s_y² + C₂)
structure  = (s_xy + C₃)/(s_x s_y + C₃)
           = (2s_xy + C₂)/(2s_x s_y + C₂)
```

The structure denominator cancels the contrast numerator:

```text
SSIM = [(2μ_xμ_y + C₁)(2s_xy + C₂)] / [(μ_x² + μ_y² + C₁)(s_x² + s_y² + C₂)]
C₁ = (0.01·255)² = 6.50        C₂ = (0.03·255)² = 58.52
```

For independent zero-mean noise, s_xy = s_x² and s_y² = s_x² + σ²:

```text
SSIM ≈ (2s_x² + C₂)/(2s_x² + σ² + C₂)
```

The same noise costs more in flat areas than in texture, roughly as eyes judge it. **[derived]**

Step 4. Residual spectrum and autocorrelation. A score says how much error exists, not what kind. Let Ê be the Fourier transform of e:

```text
S_e(f) = |Ê(f)|²/N        average of S_e over all f = MSE
```

- White noise: flat.
- Blur with filter spectrum H_f: S_e = |H_f − 1|²·S_x, a faded copy of the scene's edges.
- JPEG: peaks at multiples of ⅛.
- A shift by δ pixels: |e^(−i2πfδ) − 1|² = 4·sin²(πfδ), times S_x.

The autocorrelation of e, from method 3, shows the same in pixel units.

### Worked example

Four pixels:

```text
x = 100 110 120 130     y = 102 108 122 132     e = 2 −2 2 2
ē = 1      MSE = 16/4 = 4      Var(e) = 3      1² + 3 = 4
PSNR = 10·log₁₀(65025/4) = 42.11 dB

μ_x = 115    μ_y = 116
s_x² = 500/4 = 125    s_y² = 552/4 = 138
s_xy = (210 + 40 + 30 + 240)/4 = 130
first factor  = 26686.50/26687.50 = 0.99996
second factor = 318.52/321.52     = 0.99067
SSIM = 0.9906
```

What a score hides: residuals 2, −2, 2, −2 and 2, 2, −2, −2 both have MSE 4. Wrapping round at the end, their lag-1 autocorrelations are −1 and 0. The first is a fine pattern, the second is coarser.

### Assumptions and failures

- The images line up. A small shift makes e about δ times the local slope, so edges dominate every score. Align first, and refuse images of different size.
- Brightness and colour handling match. A gamma difference shows as error that follows brightness. Plot e against x.
- The reference is clean. If it has independent noise, both noise variances add in the MSE.
- PSNR values compare only for the same scene and peak value.

### Synthetic test

Use a reference that is flat at 128, and add white noise, σ = 5. Keep floats.

- Expected PSNR = 10·log₁₀(65025/25) = 34.15 ± 0.05 dB. On 512×512 the MSE has a relative error of 0.28%, or 0.012 dB, and the tolerance is four of those.
- Expected SSIM = 0.71 ± 0.02 with the usual 11×11 Gaussian window. The formula gives 58.52/83.52 = 0.70. My estimate is that the small window raises it by about 0.01.
- Expected lag-1 autocorrelation 0 ± 0.01, about five standard errors of 1/512.
- Identical images: MSE 0, SSIM 1, PSNR reported as infinite.

### Cost

MSE and PSNR: 3 operations per pixel. SSIM: about 125 to 235, from five separable 11-tap filters. The spectrum: about 90.

### Recommendation

**Build in wave two.** It is standard math, and its residual view can check every other detector on planted data.

### Sources

- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image quality assessment: from error visibility to structural similarity", IEEE Transactions on Image Processing, 2004. unconfirmed (not checked; the helper guard blocks web access)
- Z. Wang, A. C. Bovik, "Mean squared error: love it or leave it?", IEEE Signal Processing Magazine, 2009. unconfirmed (not checked; the helper guard blocks web access)

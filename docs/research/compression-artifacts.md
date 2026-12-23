# Compression artifacts: second-wave detector specs

> Status: draft written by a helper on 2026-12-23. The lead sampled it but has not checked it line by line. Sources are from memory and unconfirmed. Worked numbers were done by hand and have not been run. Thresholds marked as a guess need calibration. Check a formula against its source before writing code from it.

This note specifies four detectors: block grids of unknown size and offset, DCT quantization combs, ringing, and banding.

Labels: **[derived]** is worked out here, **[paper]** is recalled from published work, **[guess]** is my own choice and needs calibration. No source here has been checked online.

Shared symbols:

```text
y[r,c]   grey value at row r, column c, on a 0 to 255 scale
H, W     image height and width in pixels
σ        standard deviation of the noise, in grey levels
E[·]     expected value (long-run average)
```

"Level" means one grey level. Row versions of a formula come from swapping r and c.

## 1. Block grids with unknown period and phase

### What it detects

A regular grid of small brightness steps left by block-based compression. The spacing (period) and the position of the first line (phase) are both unknown.

### The math

Step 1. Measure the jump into each column, then subtract the typical jump beside it.

```text
d[r,c] = y[r,c] − y[r,c−1]
e[r,c] = |d[r,c]| − ½( |d[r,c−1]| + |d[r,c+1]| )
```

On a smooth ramp all three jumps are equal, so e = 0. At an isolated step of height s in a flat area, e = |s| on the step and −|s|/2 on each side. **[derived]**

Step 2. Average down the rows. Clip first, so that one strong scene edge cannot dominate. T is the clip limit, 10 levels. **[guess]**

```text
A[c] = (1/H) · Σ_r min( max( e[r,c], −T ), T )
```

Step 3. For an integer period p and phase q, call column c "on" when c mod p = q. Let n₁, M₁ be the count and mean of A over the on columns, and n₀, M₀ the same over the others. If there is no grid and the values of A are independent with variance v:

```text
Var(M₁) = v/n₁        Var(M₀) = v/n₀
Var(M₁ − M₀) = v·(1/n₁ + 1/n₀)
```

Estimate v from both groups together, then divide the difference by its standard deviation:

```text
v̂ = [ Σ_on (A − M₁)² + Σ_off (A − M₀)² ] / (n₁ + n₀ − 2)
S(p,q) = (M₁ − M₀) / √( v̂·(1/n₁ + 1/n₀) )
```

Pick the pair with the largest S, and require n₁ ≥ 2. Pooling matters. If v̂ came from the off group only, half the true period could win, because its off group holds no grid lines at all.

Step 4. Set the threshold. Periods 2 to 32 give 2 + 3 + ... + 32 = 527 pairs. The largest of 527 independent standard normal values is about √(2·ln 527) = 3.5. Neighbouring A values share jumps, so they are not independent. Start at S > 6. **[guess]**

Step 5. Crop offset. If a crop removes a columns, an old boundary at column 8k moves to 8k − a:

```text
q = (−a) mod 8        a = 3 gives q = 5
```

Step 6. Fractional period. An upscale by z turns period 8 into P = 8z, which may not be an integer. Use a Fourier sum on A with its mean removed. Suppose n lines of height h sit at c = q + kP:

```text
F(f) = Σ_c A[c]·e^(−i2πfc)
F(1/P) = h·Σ_k e^(−i2π(q + kP)/P)
       = h·e^(−i2πq/P)·Σ_k e^(−i2πk)
       = h·n·e^(−i2πq/P)              because e^(−i2πk) = 1
q = −P·arg F(1/P) / (2π)   (mod P)
```

So the peak position gives P and its angle gives q. The same alignment happens at every harmonic m/P. Score each P by the mean of |F(m/P)|² over m/P ≤ ½. Period P/2 also hits only true harmonics, so take the largest P whose score is within 10% of the best. **[guess]**

Half a frequency bin of error is δf = 1/(2W). Since P = 1/f, the period error is:

```text
δP ≈ P²·δf = P²/(2W)
```

**Video.** Modern codecs mix block sizes inside a frame. Every boundary still lies on a multiple of the smallest unit, commonly 4 or 8 pixels. **[paper]** If only a fraction o of the possible boundaries is used, A on the grid falls to about o·h. Search for the smallest unit, in tiles. A deblocking filter spreads a step s over L pixel gaps, so each jump is s/L. For L ≥ 3 the centre jump has equal neighbours and e = 0 there. **[derived]**

### Worked example

One row, 12 pixels, true period 4, phase 2:

```text
c:   0  1  2  3  4  5  6  7  8  9 10 11
y:  10 10 14 14 14 14 11 11 11 11 15 15
|d| (c = 1..11):  0  4  0  0  0  3  0  0  0  4  0
e   (c = 2..10):  4 −2  0 −1.5  3 −1.5  0 −2  4
```

For p = 4, q = 2 the on columns are 2, 6, 10:

```text
M₁ = (4 + 3 + 4)/3 = 3.667
M₀ = (−2 + 0 − 1.5 − 1.5 + 0 − 2)/6 = −1.167
squares about the means: 0.667 + 4.333 = 5.000
v̂ = 5.000/7 = 0.714
S = 4.833 / √(0.714·(1/3 + 1/6)) = 4.833/0.598 = 8.09
```

The same steps give S = 3.77 for p = 2, q = 0 and S = 3.44 for p = 8, q = 2. The true period wins.

### Assumptions and failures

- The grid is axis-aligned. After a rotation, A smears out and S drops to the noise level.
- Scene edges are not periodic. Windows, tiles and text can be, and give a false grid. Require the same period in rows and columns, and in several tiles.
- Steps survived later processing. After deblocking or blur, S is low. Report "no visible grid", never "not compressed".
- The upscale is modest. For z ≥ 3 each step becomes a ramp of three or more gaps and e nearly vanishes. Shrink the image by 2 and retry.

### Synthetic test

Plant 8×8 blocks on a 512×512 image at level 128. Each block gets a constant offset from a normal distribution with standard deviation 2. Add white noise, σ = 1. Keep floats. Crop 3 columns and 5 rows.

- Expected: p = 8 in both directions, column phase 5, row phase 3. Tolerance: exact, because the search is over integers.
- Expected mean of A on the grid: 1.40. A normal value with standard deviation s has mean absolute value 0.798·s. Grid jumps have s = √(2² + 2² + 1² + 1²) = 3.162, giving 2.523. Other jumps have s = √2, giving 1.128. The difference is 1.395. Tolerance ±0.15: about 63 lines times 64 independent blocks give a standard error near 0.03, so this is five of them.
- Upscale the uncropped image by 1.5 to 768 pixels: P = 12 ± 0.1, from δP = 144/1536 = 0.094.
- Control with noise only: S below the threshold.

### Cost

About 15 operations per pixel for both directions. The search runs on one row-length profile, so it adds almost nothing.

### Recommendation

**Build in wave two**, integer and fractional periods. The DCT detector below needs the phase. Leave codec-specific video analysis for later, since it needs the coded stream or many frames to be reliable.

### Sources

- Z. Fan, R. L. de Queiroz, "Identification of bitmap compression history: JPEG detection and quantizer estimation", IEEE Transactions on Image Processing, 2003. unconfirmed (not checked; the helper guard blocks web access)
- W. Li, Y. Yuan, N. Yu, "Passive detection of doctored JPEG image via block artifact grid extraction", Signal Processing, 2009. unconfirmed (not checked; the helper guard blocks web access)
- P. List, A. Joch, J. Lainema, G. Bjøntegaard, M. Karczewicz, "Adaptive deblocking filter", IEEE Transactions on Circuits and Systems for Video Technology, 2003. unconfirmed (not checked; the helper guard blocks web access)
- A. Norkin and others, "HEVC deblocking filter", IEEE Transactions on Circuits and Systems for Video Technology, 2012. Full author list not recalled. unconfirmed (not checked; the helper guard blocks web access)

## 2. DCT coefficient combs

### What it detects

Whether pixels once passed through JPEG, and how coarse the rounding was. It works even when the file is now a PNG.

### The math

The discrete cosine transform (DCT) rewrites an 8×8 block as 64 cosine patterns. For u, v from 0 to 7, with α(0) = 1/√2 and α = 1 otherwise:

```text
C(u,v) = ¼·α(u)·α(v)·Σᵢ Σⱼ (y[i,j] − 128)
         · cos((2i+1)uπ/16) · cos((2j+1)vπ/16)
```

Step 1. JPEG divides each coefficient by an integer step Q, rounds, and multiplies back:

```text
k = round(C/Q)        Ĉ = k·Q
```

So for a given (u,v), only multiples of Q survive. A histogram over all blocks is a comb with teeth Q apart.

Step 2. The decoder rounds pixels to integers, which blurs the teeth. A rounding error t is close to uniform on −½ to ½:

```text
Var(t) = ∫ t² dt from −½ to ½ = 2·(½)³/3 = 1/12
```

The DCT is orthonormal: each coefficient is a weighted sum of the 64 pixels whose squared weights add to 1. Independent errors then give:

```text
C′ = k·Q + ε        Var(ε) = (1/12)·Σ weights² = 1/12
standard deviation of ε = 0.289
```

Step 3. Score a candidate step s over n blocks. Drop values with |C′| < 1, since zeros fit every step.

```text
R(s) = (1/n)·Σ cos(2π·C′/s)
```

At s = Q the whole multiples cancel, because cos(2πk + a) = cos a. For a normal ε with variance V, E[cos(aε)] = e^(−a²V/2). With a = 2π/Q and V = 1/12:

```text
E[R(Q)] = E[cos(2πε/Q)] = e^(−(4π²/Q²)·(1/12)/2)
        = e^(−π²/(6Q²)) = e^(−1.645/Q²)
```

This is 0.19 for Q = 1, 0.66 for Q = 2 and 0.96 for Q = 6. Without a comb, R is near 0. A step of 1 is therefore invisible. **[derived]**

Divisors of Q also score well, since a multiple of 6 is a multiple of 3. Test whole steps from 2 to 50, and no higher than the largest |C′|. Take the largest s with R(s) above half its predicted value. **[guess]**

Step 4. Map to quality. The common libjpeg rule scales a base table B(u,v) by a factor G from the quality setting q_f **[paper]**:

```text
G = 5000/q_f       for q_f < 50
G = 200 − 2·q_f    for q_f ≥ 50
Q = floor( (B·G + 50)/100 ), limited to 1..255
```

Ignore the rounding and invert:

```text
G ≈ 100·Q/B
q_f = (200 − G)/2  if G ≤ 100,  otherwise  5000/G
```

Take the median of G over all coefficients with a found step.

Step 5. Double compression. The first pass uses step Q₁, the second Q₂. A value k₁Q₁ lands in bin k₂ = round(k₁Q₁/Q₂). Let g be the greatest common divisor of Q₁ and Q₂:

```text
(k₁ + Q₂/g)·Q₁/Q₂ = k₁Q₁/Q₂ + Q₁/g
```

Q₁/g is an integer, so rounding just shifts by it. The number of k₁ values landing in each bin therefore repeats every Q₁/g bins. The histogram shows periodic gaps or double-height bins. If Q₁ divides Q₂, the period is 1 and nothing shows. **[derived]**

### Worked example

True step Q = 6. Six readings and their errors:

```text
C′:  5.8  12.3  −6.1  17.9  −11.8  6.2
ε:  −0.2   0.3  −0.1  −0.1    0.2  0.2

R(6) = [3·cos(12°) + cos(18°) + 2·cos(6°)]/6
     = [3·0.9781 + 0.9511 + 2·0.9945]/6 = 0.979
R(3) = [3·cos(24°) + cos(36°) + 2·cos(12°)]/6
     = [3·0.9135 + 0.8090 + 2·0.9781]/6 = 0.918
R(5) = (0.536 − 0.969 + 0.187 − 0.876 − 0.637 + 0.063)/6 = −0.283
```

The largest good step is 6. For (u,v) = (1,1) the base value is B = 12, so G ≈ 50 and q_f ≈ 75. Going forward, (12·50 + 50)/100 = 6.5, and the floor is 6. Any even G from 46 to 54 also gives 6, so this one coefficient only says quality 73 to 77.

Double compression with Q₁ = 5, Q₂ = 3: values 0, 5, 10, 15, 20, 25 divided by 3 round to bins 0, 2, 3, 5, 7, 8. Bins 1, 4 and 6 stay empty. The pattern repeats every 5 bins, as predicted.

### Assumptions and failures

- The block phase is right. With a wrong phase each new block mixes old blocks and the comb disappears. Use the phase from detector 1.
- No resize, blur or colour edit came after. Any of these fills the gaps, and R falls toward 0. A null reading proves nothing.
- Pixels were not clipped. Skip blocks containing 0 or 255.
- The encoder used the libjpeg tables. Cameras and photo editors often use their own. Call the output "libjpeg-equivalent quality" and also show the raw steps.
- Enough nonzero values exist. Smooth images leave high-frequency bins empty. Report "unknown" below 100 values. **[guess]**

### Synthetic test

Fill 4,096 blocks (512×512) with coefficients from a Laplace distribution of scale 20, a sharp-peaked bell shape. Quantize with Q = 6, invert, add 128, round to integers.

- Expected: s = 6 exactly, since the candidates are integers.
- Expected: R(6) = 0.955 ± 0.01. About 3,500 values give a sampling error near 0.001. The rest covers ε not being exactly normal.
- Controls: Q = 1 and an unquantized image both return "no step found". A crop with the wrong phase does too.
- Double case Q₁ = 5, Q₂ = 3: histogram period of 5 bins, exact.

### Cost

A separable DCT costs 16 multiply-adds per pixel. Testing 49 steps on 15 coefficients costs 735 cosines per block, about 12 per pixel.

### Recommendation

**Build in wave two** for the step and quality estimate, since the reading is exact and easy to test. Do double compression **later**. It answers a history question more than a visible-artifact question.

### Sources

- Fan and de Queiroz, 2003, as in section 1. unconfirmed (not checked; the helper guard blocks web access)
- N. Ahmed, T. Natarajan, K. R. Rao, "Discrete cosine transform", IEEE Transactions on Computers, 1974. unconfirmed (not checked; the helper guard blocks web access)
- ITU-T Recommendation T.81, the JPEG standard with the example tables, 1992. unconfirmed (not checked; the helper guard blocks web access)
- Independent JPEG Group, libjpeg source, file jcparam.c, for the quality rule. Version not recalled. unconfirmed (not checked; the helper guard blocks web access)
- J. Lukáš, J. Fridrich, "Estimation of primary quantization matrix in double compressed JPEG images", Digital Forensic Research Workshop, 2003. unconfirmed (not checked; the helper guard blocks web access)

## 3. Ringing near edges

### What it detects

Ripples that run alongside strong edges and fade with distance.

### The math

Step 1. Why ripples appear. Let a step of height a sit at t = 0. Remove all frequencies above a cutoff f_c. The matching filter is:

```text
h(t) = ∫ e^(i2πft) df from −f_c to f_c = sin(2πf_c·t)/(πt)
```

The output is the running sum of h. Substitute w = 2πf_c·s, so ds/s = dw/w:

```text
out(t) = a·∫ h(s) ds from −∞ to t
       = a·[ ½ + Si(2πf_c·t)/π ]
Si(z)  = ∫ sin(w)/w dw from 0 to z
```

The ½ comes from the left half, whose integral of sin(w)/w is π/2. The slope is zero where sin(w) = 0, so peaks and troughs sit at w = π, 2π, 3π:

```text
t = 1/(2f_c):  Si(π)  = 1.852  →  out = 1.089·a
t = 2/(2f_c):  Si(2π) = 1.418  →  out = 0.951·a
t = 3/(2f_c):  Si(3π) = 1.675  →  out = 1.033·a
```

This is the Gibbs effect. The overshoot is about 9% of the step for any cutoff. A lower cutoff only makes the ripples wider. Coarse JPEG rounding of high-frequency coefficients acts similarly, but only inside the 8×8 block. **[derived]**

Step 2. A measurable definition. Find strong, straight edges. On each side, sample along the direction across the edge, with pixel 0 the first pixel past the edge. Average over N neighbouring edge positions to get one profile. Define:

```text
near  = pixels 2 to 9        far = pixels 14 to 21
b     = median of the far band (the settled level)
a     = difference of b between the two sides
u[t]  = (profile[t] − b)/a
E_near = mean of u² over near      E_far = mean of u² over far
R_ring = √( max(0, E_near − E_far) )
```

If ripple and noise are independent, their energies add, so subtracting E_far removes the noise share. Averaging N positions keeps ripples that are locked to the edge. Unlocked texture shrinks as 1/√N.

Step 3. Separate ringing from sharpening. Sharpening adds back λ times the difference from a blurred copy. Φ is the normal cumulative curve and s the blur width. For a step from 0 to a, on the bright side:

```text
out(t) = a + λ·( a − a·Φ(t/s) ) = a·[ 1 + λ·(1 − Φ(t/s)) ]
```

Since 1 − Φ is positive and only falls, the halo stays above a and never crosses it. So count sign changes Z of u in the near band, ignoring values smaller than √E_far. A halo gives Z = 0. Ringing gives Z ≥ 2. **[derived; the limit of 2 is a guess]**

### Worked example

An edge from 100 to 200, so a = 100. Bright side, in levels away from 200:

```text
far:      0  1 −1  0  1 −1  0  0    mean square = 4/8 = 0.5
ringing:  9 −5  3 −2  1 −1  1  0    mean square = 122/8 = 15.25
halo:     9  5  3  2  1  1  1  0    mean square = 122/8 = 15.25

R_ring = √(15.25 − 0.5)/100 = 3.84/100 = 0.038   for both
Z = 6 for ringing,  Z = 0 for the halo
```

Energy alone cannot separate them. The sign count can.

### Assumptions and failures

- The edge is straight and isolated for 21 pixels. Near corners or thin lines the bands hold other structure, and R_ring is too high. Skip such edges.
- The side is flat. Shading adds one-signed energy, so R_ring rises while Z stays low.
- Texture is equal in both bands. If it occurs only near the edge, it looks like ringing. Averaging helps only when it is not locked to the edge.
- Strong sharpening of a ringing image shows both. Report R_ring and Z together.

### Synthetic test

Plant a 100-level vertical step in a 512×512 image. Apply an ideal low-pass at f_c = ¼ cycles per pixel across it, then add noise, σ = 1. On a pixel grid the filter is h[0] = ½ and h[n] = sin(πn/2)/(πn), so sums replace the integral. All weights left of zero add to ¼:

```text
out[0]    = ¼ + ½            = 0.7500
out[1,2]  = 0.7500 + 1/π     = 1.0683
out[3,4]  = 1.0683 − 1/(3π)  = 0.9622
out[5,6]  = 0.9622 + 1/(5π)  = 1.0259
out[7,8]  = 1.0259 − 1/(7π)  = 0.9804
out[9]    = 0.9804 + 1/(9π)  = 1.0158
```

- Overshoot is 6.8%, not 9%, because pixels sample the ripple off its peak.
- In levels, E_near = 12.35. Continuing the sum to pixel 21 gives E_far = 0.82. Expected R_ring = √11.53/100 = 0.034, with Z = 4.
- Tolerance ±0.003. Averaging 256 rows leaves noise of 0.06 levels, and the image wrapping round adds about 0.12.
- Control: the same step with sharpening only gives Z = 0.

### Cost

About 15 operations per pixel to find edges. If 3% of pixels are edges, sampling two 22-pixel profiles at 8 operations per sample adds about 11.

### Recommendation

**Build in wave two**, limited to strong straight edges. Always show Z beside the energy.

### Sources

- J. W. Gibbs, "Fourier's series", Nature, 1898 and 1899. Exact issues not recalled. unconfirmed (not checked; the helper guard blocks web access)
- E. Hewitt, R. E. Hewitt, "The Gibbs-Wilbraham phenomenon: an episode in Fourier analysis", Archive for History of Exact Sciences, 1979. unconfirmed (not checked; the helper guard blocks web access)
- P. Marziliano, F. Dufaux, S. Winkler, T. Ebrahimi, "Perceptual blur and ringing metrics: application to JPEG2000", Signal Processing: Image Communication, 2004. unconfirmed (not checked; the helper guard blocks web access)

## 4. Banding in smooth gradients

### What it detects

Visible stripes where a smooth gradient has too few levels, so it turns into a staircase.

### The math

Step 1. Width of a band. A ramp x rises g levels per pixel. Rounding to a step Δ gives Δ·round(x/Δ). The ramp needs w pixels to climb one step:

```text
g·w = Δ   →   w = Δ/g
```

With β bits over the 0 to 255 range, Δ = 255/(2^β − 1). That is 1 for 8 bits, 4.05 for 6 bits and 0.25 for 10 bits. A slope of 0.05 at 8 bits makes bands 20 pixels wide. At 10 bits they are 5 pixels wide with a quarter of the height.

Step 2. Why dithering helps. Dithering adds small random noise δ before rounding. Write x = (k + φ)Δ with 0 ≤ φ < 1, and let δ be uniform on −Δ/2 to Δ/2. The result is (k+1)Δ when x + δ ≥ (k + ½)Δ:

```text
P(up) = P( δ ≥ (½ − φ)Δ ) = [ Δ/2 − (½ − φ)Δ ]/Δ = φ
E[output] = kΔ + φΔ = x
Var(output) = φ(1 − φ)Δ²,  average over φ = (½ − ⅓)Δ² = Δ²/6
```

The average is now correct, so the stairs vanish. The price is noise: Δ²/6 of error power instead of Δ²/12. **[derived]**

Step 3. A measurable definition. A pixel is **flat** when all 25 pixels in its 5×5 window are equal. A flat pixel is **banded** when, within 16 pixels along its row or column, another flat pixel differs by 1 to 5 levels. **[guess for 5, 16 and 5 levels]**

```text
B = (number of banded pixels)/(H·W)
step height = median of those differences
```

For bands of width w across a horizontal ramp, a band loses 2 pixels at each side to the window:

```text
B = 0          for w < 5
B = (w − 4)/w  for 5 ≤ w ≤ 28
B = 24/w       for w > 28   (only 12 pixels per side are in reach)
```

Step 4. The contrast-aware multiscale idea. The CAMBI index drops the need for exact flatness. **[paper, formula from memory]** Let p₀ be the share of window pixels with the centre's value and p_k the share k levels away:

```text
c_k = p₀ · max( p_k/(p₀ + p_k),  p₋k/(p₀ + p₋k) )
```

If the window holds only two levels, p₀ + p_k = 1 and c_k = p₀(1 − p₀). This peaks at ¼ when the halves are equal, exactly on a band edge. Larger k gets more weight because taller steps are easier to see. Repeating on half-size copies catches wide bands and averages out light noise.

### Worked example

All rows are the same: x = 100 + 0.125·c for c = 0 to 31, rounded half up.

```text
value 100: c = 0..3      101: c = 4..11     102: c = 12..19
value 103: c = 20..27    104: c = 28..31
width = 1/0.125 = 8, matching the three full bands
flat pixels: 6..9, 14..17, 22..25  →  12
each has a flat pixel one level away at distance 8
B = 12/32 = 0.375       (ignoring the top and bottom rows)
```

Over the three full bands, 12/24 = 0.5, matching (8 − 4)/8. For step 4, take the window c = 8 to 15 around the band edge. Four columns are 101 and four are 102, so p₀ = p₁ = ½ and c₁ = ½·½/(½ + ½) = 0.25.

### Assumptions and failures

- No noise after rounding. Noise with σ = 0.3, rounded again, leaves one pixel unchanged with probability 0.90, and all 25 with 0.90²⁵ ≈ 0.08. B collapses although stripes may still be visible. This is the main weakness, and the reason for step 4.
- Flat art does not use near-equal colours. Two flat fills 3 levels apart count as banded. Show the map so a person can judge.
- Bands are at least 5 pixels wide. Narrower ones read 0, but they are also harder to see.
- Steps are at most 5 levels. Stronger posterization needs a higher limit.

### Synthetic test

Plant x = 64 + 0.05·c on 512×512 and round to integers.

- Expected: step 1, width 20. There are 25 full bands with 16 flat columns each, plus 6 in the first partial band: 406 of 512 columns. Two rows at the top and bottom are lost, so B = 0.793·508/512 = 0.787.
- Tolerance ±0.01, for ties at exactly one half moving an edge by a pixel.
- Control: dither with uniform noise before rounding. B must be below 0.05. Adding up the chance that a whole 5×5 window agrees, at each distance from an exact level, gives at most 0.035.

### Cost

About 25 operations per pixel: running minimum and maximum for flatness, plus four directional scans. A multiscale version is likely several times that. **[guess]**

### Recommendation

**Build the flat-window version in wave two.** It suits renders and clean exports. Add the multiscale version **later**, once noisy banded examples exist to tune it on.

### Sources

- P. Tandon, M. Afonso, J. Sole, L. Krasula, "CAMBI: contrast-aware multiscale banding index", Picture Coding Symposium, 2021. unconfirmed (not checked; the helper guard blocks web access)
- Z. Tu, J. Lin, Y. Wang, B. Adsumilli, A. C. Bovik, "BBAND index: a no-reference banding artifact predictor", ICASSP, 2020. unconfirmed (not checked; the helper guard blocks web access)
- L. G. Roberts, "Picture coding using pseudo-random noise", IRE Transactions on Information Theory, 1962. unconfirmed (not checked; the helper guard blocks web access)

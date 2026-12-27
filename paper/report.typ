#import "template.typ": *

#show: report.with(
  title: [When Should a Robot Trust Its Camera? \ Learned Measurement Noise for Marker-Based Localisation],
  author: "Ahmed Shaaban",
  abstract: [
    A mobile robot corrects its wheel odometry with camera measurements of known
    markers in an extended Kalman filter, which has to be told how wrong each
    measurement may be. We compare one fixed noise for all detections with a
    function of distance and viewing angle and with a small network that reads six
    features of each detection. Everything is simulated, with rendered images. In
    conditions like the training data the network lowers the position error from
    #pos("same", "fixed") to #pos("same", "learned") cm, and the 95 % ellipse holds
    the true position #cov("same", "learned") % of the time instead of
    #cov("same", "fixed") %. In a mix of harder conditions the errors are
    #pos("mix", "fixed") and #pos("mix", "learned") cm. The gain is small in
    absolute terms, the ellipse is still too small in darkness
    (#cov("dark", "learned") %), and no noise model repairs a wrongly calibrated
    camera.
  ],
)

= Question

Wheel odometry drifts, so a robot that knows where markers hang can correct its
pose each time the camera sees one. The filter weighs a measurement against its
own prediction by the measurement covariance. A common shortcut is one constant
covariance, although a marker that is far, tilted, blurred or partly covered is
measured worse than a near and sharp one.

We ask: does a small network that predicts the error of each detection give
better localisation and a more honest filter, and does it still help in
conditions it was not trained on? Four hypotheses were written down before the
experiments:

- *H1.* Predicted noise gives a lower position error than the best fixed noise,
  and the gain is largest when conditions change during the run.
- *H2.* An analytic model of distance and viewing angle gets most of the gain in
  clean images, but not under blur or low light, which it cannot see.
- *H3.* With predicted noise the 95 % ellipse contains the true position close to
  95 % of the time.
- *H4.* Under conditions much worse than in training the network becomes
  overconfident, and a gate on the innovation limits the damage.

= Related work

Square binary markers with an error-correcting dictionary can be detected
reliably, also when partly hidden @garrido2014. The pose of a flat target can be
solved from its corners with infinitesimal plane-based pose estimation
@collins2014, which we use through OpenCV. Adámek et al. @adamek2023 give
analytical models of the variance of pose estimates from planar markers for
mobile robot localisation; our analytic baseline takes this idea but not their
formulas. Hinderer et al. study where to place ArUco markers for planar indoor
localisation @hinderer2025; here the placement is random.

A network can output a mean and a variance and be trained with the Gaussian
likelihood @nix1994. Kendall and Gal separate noise that is inherent in the data
from uncertainty about the model @kendall2017; our network predicts only the
former, so it has no way to say that an input is unlike its training data. Liu et
al. learn measurement covariances for state estimation with deep networks from
sensor data @liu2018. Our model is far smaller and reads a few hand-chosen
features instead of the image. The filter, the gate and the consistency measures
are standard @barshalom2001. The nodes use ROS 2 @macenski2022.

= Method

== Simulator

A differential-drive robot drives between random points in a rectangular room,
4 to 6 m by 3.5 to 5 m, with 16 markers of side 20 cm on the walls. It drives at
up to 0.3 m/s and turns at up to 1.5 rad/s. Wheel readings arrive at 20 Hz with
white noise, a radius error of 1 % that stays fixed during a run, and slips: each
reading has a 2 % chance of being up to twice too long.

A level pinhole camera (640 × 480, focal length 500 pixels) takes five images per
second. The markers, walls and floor are rendered, then motion blur from the
true turning speed and the exposure time, a light factor, sensor noise and,
in some conditions, grey discs over marker edges are applied (@view).

#figure(
  image("../docs/figures/camera_view.png", width: 92%),
  caption: [A rendered image with the detected markers outlined.],
) <view>

== Filter

The state is the pose $bold(x) = (x, y, theta)$ with covariance $P$. Each wheel
reading moves it with the differential-drive model; the process noise is
$4 times 10^(-4)$ m² per metre of wheel travel, more than the white noise alone,
to leave room for slip and radius errors. A detection gives
$bold(z) = (r, beta, psi)$: range and bearing of the marker centre from the
camera and the direction the marker faces, relative to the robot. With
measurement model $h$, its Jacobian $H$ and innovation
$bold(nu) = bold(z) - h(bold(x))$,
$ S = H P H^top + R, quad K = P H^top S^(-1), quad bold(x) <- bold(x) + K bold(nu). $
$P$ is updated in Joseph form. The noise $R$ is diagonal and is what the models
below provide. The gate rejects a detection if
$bold(nu)^top S^(-1) bold(nu)$ exceeds the 99.9 % value of $chi^2$ with three
degrees of freedom. The marker map and, up to a small error, the start pose are
known.

== Noise models

*Fixed.* Three standard deviations, chosen by a grid search for the lowest
position error on 20 development runs. Each grid step is a factor of two around
a robust estimate of the error spread. The fixed filter with gate was tuned
separately in the same way.

*Fixed, likelihood fit.* The same, but set to the root mean square errors of the
training detections, which maximises their likelihood. It was added to separate
what the network gains by looking at each detection from what it gains by the
way it is fitted.

*Analytic.* For each of the three components the log variance is linear in
$log d$, $alpha$ and $alpha^2$ plus a constant, with distance $d$ and viewing
angle $alpha$.

*Learned.* A network with two hidden layers of 32 tanh units maps six features to
the three log variances: side length in pixels, viewing angle, sharpness,
contrast, reprojection error and distance. Skewed features are log-scaled and all
are standardised. For an error $e$ and a predicted variance $sigma^2$ the loss
per component is
$ cal(L) = 1/2 (log sigma^2 + e^2 / sigma^2). $
The analytic model is fitted with the same loss and optimiser (Adam). In the
gradient, $e^2 \/ sigma^2$ is capped at 100 so that one gross error cannot throw
the fit around, and predicted standard deviations are kept within fixed bounds.

*Condition statistics.* One noise per test condition, set to the true root mean
square errors of its test detections. No robot knows this. It was planned as an
upper bound, but it is not one, since it cannot tell a good detection from a bad
one.

== Training

The data are #thousands(training.train_detections) detections from 120 runs of 60 s in clean
images: exposure 5 to 15 ms, light 0.6 to 1.1, sensor noise 1.5 to 3 grey
levels. Another 20 runs choose the epoch with the lowest loss. Five networks are
trained with different seeds. The validation loss is #loss("fixed") for the tuned
fixed noise, #loss("fixed_likelihood") for the likelihood fit,
#loss("analytic") for the analytic model and #network-loss(true) to
#network-loss(false) for the five networks (lower is better).

== ROS 2 nodes

Four nodes in ROS 2 Jazzy (simulator, detector, localizer, evaluator) wrap the
same library that the experiments call. A launch test runs them for a short drive and
checks that their poses equal the library's to within $10^(-8)$. The experiments use the
library, without ROS.

= Experiments

Each test condition has 50 runs of 60 s in rooms and on routes used neither for
training nor for tuning. All methods see the same images and wheel readings.

- *As in training:* the training distribution.
- *Strong blur:* exposure 40 ms.
- *Darkness:* light 0.15 and sensor noise 4.
- *Occlusion:* each marker is partly covered with probability 0.5.
- *Wrong focal length:* the true focal length is 5 % longer than the filter and
  the pose solver assume.
- *Changing mix:* the first four, changing every 10 s.

The strength of each condition was set once and not changed after seeing
results. We report the root mean square position error, the coverage of the
95 % ellipse of the position (the share of time steps at which it contains the
true position), the heading error, the worst error of a run, the normalised
estimation error squared (NEES, ideally 3 for a consistent filter
@barshalom2001) and the share of lost runs (error above 0.5 m). Values are means
over runs, with the five networks averaged within each run. Intervals are 95 %
bootstrap intervals over runs; differences are paired by run.

= Results

#place(top, scope: "parent", float: true)[
  #figure(
    result-table("position_rmse_m"),
    caption: [Position error in cm, mean of 50 runs with 95 % interval. Lower is better.],
    kind: table,
  ) <position>
  #v(0.5em)
  #figure(
    result-table("coverage_95"),
    caption: [Coverage of the 95 % ellipse in %. 95 is right, lower is overconfident.],
    kind: table,
  ) <coverage>
]

#place(top, scope: "parent", float: true)[
  #figure(
    image("../docs/figures/results.png", width: 92%),
    caption: [Position error and coverage of four of the noise models, with 95 % intervals.],
  ) <main>
]

Markers matter far more than the choice of noise model. With odometry alone the
error is #pos("same", "odometry") cm and #val("same", "odometry", "lost") % of the
runs get lost. With markers no method lost a run, in any condition.

As in training, the network has the lowest error, #pos("same", "learned") cm
against #pos("same", "fixed") cm for fixed noise, and a coverage of
#cov("same", "learned") % (@position, @coverage, @main). The same holds in strong
blur. In darkness and in the mix it is still ahead of fixed noise, but its
ellipse is too small: #cov("dark", "learned") and #cov("mix", "learned") %. In
occlusion the network alone gains nothing clear in position; with the gate its
error drops to #pos("occlusion", "learned_gate") cm and coverage rises to
#cov("occlusion", "learned_gate") %. Heading errors hardly differ between the
models outside the focal length case: as in training they are
#val("same", "fixed", "heading_rmse_rad") mrad for fixed noise and
#val("same", "learned", "heading_rmse_rad") mrad for the network.

The paired differences (@differences) show which gains are larger than the
variation between runs. The intervals are not corrected for the number of
comparisons.

#place(top, scope: "parent", float: true)[
  #figure(
    difference-table((
      ("learned - fixed", "learned − fixed"),
      ("learned - analytic", "learned − analytic"),
      ("learned - fixed_likelihood", "learned − likelihood fit"),
      ("analytic - fixed", "analytic − fixed"),
      ("learned_gate - learned", "gate − no gate (learned)"),
      ("fixed_gate - fixed", "gate − no gate (fixed)"),
    )),
    caption: [Paired differences with 95 % bootstrap intervals.],
    kind: table,
  ) <differences>
]

*Where the gain comes from.* The fixed noise fitted by likelihood already covers
#cov("same", "fixed_likelihood") % as in training, the same as the network. Much
of the gain in calibration over the tuned fixed noise is therefore due to how the
noise is fitted. The position gain is not: the likelihood fit has an error of
#pos("same", "fixed_likelihood") cm, like the tuned one. Looking at each
detection is what lowers the error, and it also adds coverage in blur, darkness
and the mix.

*Detection errors.* The errors have heavy tails. As in training, the median
absolute heading error is #detection("same", "median_abs_heading", 1, factor: 1000)
mrad but the root mean square is #detection("same", "rms_heading", 0, factor: 1000)
mrad. In darkness the root mean square errors of range, bearing and heading grow
to #detection("dark", "rms_range", 1, factor: 100) cm,
#detection("dark", "rms_bearing", 2, factor: 1000) mrad and
#detection("dark", "rms_heading", 0, factor: 1000) mrad, from
#detection("same", "rms_range", 1, factor: 100) cm,
#detection("same", "rms_bearing", 2, factor: 1000) mrad and
#detection("same", "rms_heading", 0, factor: 1000) mrad.

*NEES.* It tells a harsher story than coverage, because a few large errors raise
it. In occlusion it is #val("occlusion", "learned", "nees") for the network without
gate and #val("occlusion", "learned_gate", "nees") with gate, against
#val("occlusion", "fixed", "nees") for fixed noise. So the network improves the
coverage there while being badly wrong at some moments. @nees gives all
conditions.

#place(bottom, scope: "parent", float: true)[
  #figure(
    result-table("nees", intervals: false),
    caption: [Normalised estimation error squared of the pose, 3 for a consistent filter.],
    kind: table,
  ) <nees>
]

= The hypotheses one by one

*H1: first part mostly true, second part false.* Compared with fixed noise, the
network lowers the position error by #gain("same", "learned", "fixed") as in
training, #gain("blur", "learned", "fixed") in blur,
#gain("dark", "learned", "fixed") in darkness and
#gain("mix", "learned", "fixed") in the mix. In occlusion the gain,
#gain("occlusion", "learned", "fixed"), is not clear without the gate. The mix,
where H1 expected the largest gain, does not show it. In the focal length case
the absolute gain is large, #gain("focal", "learned", "fixed"), but every
method fails there.

*H2: false.* In clean images the analytic model does not get most of the gain: it
is no better than fixed noise, with an error of #pos("same", "analytic") cm
against #pos("same", "fixed") cm and a coverage of #cov("same", "analytic") %
against #cov("same", "fixed") %. In darkness it is slightly better than fixed
noise, by #gain("dark", "analytic", "fixed"), well short of the network.
The result is about this particular form of model; we did not try the published
formulas @adamek2023.

*H3: true only near the training conditions.* Coverage of the network is
#cov("same", "learned") % as in training and #cov("blur", "learned") % in blur,
but #cov("mix", "learned") % in the mix, #cov("occlusion", "learned") % in
occlusion, #cov("dark", "learned") % in darkness and #cov("focal", "learned") %
with a wrong focal length.

*H4: partly true.* The network is overconfident in darkness, occlusion and with
a wrong focal length, but not in blur. The gate repairs occlusion
(#cov("occlusion", "learned") to #cov("occlusion", "learned_gate") %), helps
little in darkness (#cov("dark", "learned") to #cov("dark", "learned_gate") %)
and lowers the focal length error from #pos("focal", "learned") to
#pos("focal", "learned_gate") cm, while the ellipse stays useless
(#cov("focal", "learned_gate") %). A wrong focal length biases every range in the
same direction. A noise model changes how much a measurement counts, not its
bias, and repeated biased measurements still shrink $P$.

A gate has its own risk. In an early check of the filter with other fixed noise
values, one of 20 runs drifted and the gate then rejected every detection for
several seconds: the worst error was #check-run("fixed_gate", 2017) m, against
#check-run("fixed", 2017) m without the gate. The filter has no way back from
such a lockout. It did not show in the runs used for tuning.

= Limits

- Everything is simulated. Rendered images are simpler than real ones: no lens
  distortion, no rolling shutter, no reflections, and no blur from driving
  forward. Nothing was tried on a real robot.
- The marker map and the start pose are known, and the robot moves on a plane.
- The filter treats detections as independent. A marker seen again from almost
  the same place repeats much of its error, which makes every method more sure
  than it should be.
- One room type, one camera, one marker size and one strength of each harder
  condition.
- The gains in position are a few millimetres or less, except in the focal length
  case where all methods fail.
- The fixed noise comes from a coarse grid. A finer search might narrow the
  differences slightly.
- The intervals reflect the variation between test runs, not between training
  data sets.
- We did not study why the network stays overconfident in darkness, or which of
  the six features it uses.

Code, result files and the scripts that produce every table and figure are in the
repository that holds this report.

#bibliography("../docs/references.bib", title: "References", style: "ieee")

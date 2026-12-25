/*
================================================================================
 STEP 1: THE SIMPLEST PATH TRACER THAT WORKS
================================================================================

 This file is written as a lesson. The code is short; the comments are long.

 WHAT THE PROGRAM DOES
   It makes a picture by simulating light. In the real world, light leaves a lamp
   or the sky, bounces off things, and a tiny part of it lands in your eye.

   We do it backwards. We start at the eye, shoot a ray through a pixel, and follow
   it until it finds light. Why backwards? Because almost all light that leaves a
   lamp never reaches your eye, so following it forwards would waste nearly all of
   the work. Going backwards is allowed because light paths are reversible: if light
   can go from A to B, it can also go from B to A, and it loses the same share.

 HOW THE PARTS CALL EACH OTHER

   main                      loops over every pixel, many times per pixel
    |-- trace                follows one path of light as it bounces
    |    |-- hitSphere       "does this ray hit this ball, and how far away?"
    |    |-- randomDirection picks where the path bounces next
    |    |-- sky             the light we get when a ray hits nothing
    |-- saveBmp              turns the finished numbers into an image file

 HOW TO READ THIS FILE
   C++ wants things declared before they are used, so the small tools come first and
   main comes last. A good reading order is: main, then trace, then hitSphere, then
   everything else.

 WHERE EACH IDEA IS EXPLAINED
   Part 1   structs, curly braces, operator overloading, inlining
   Part 2   vectors in math: dot product, length, normalizing
   Part 3   std::vector, memory layout, cache lines, global data
   Part 4   random numbers, state, integer overflow, functions inside a struct
   Part 5   picking a random direction fairly, references (the & in Rng& rng)
   Part 6   ray and sphere geometry, floating point error, early exit, const references
   Part 7   blending two colours
   Part 8   the path tracing algorithm, pointers, Monte Carlo, Big-O
   Part 9   binary files, bytes and bits, lambdas, RAII
   Part 10  the camera, averaging noise, timing code
   Part 11  questions to test yourself

 The list of steps for the whole project ("step 3", "the threads step") is in README.md.
================================================================================
*/

// #include pastes in the declarations of library code so that we can use it.
#include <algorithm>  // std::max, std::clamp
#include <chrono>     // clocks, for timing
#include <cmath>      // std::sqrt, std::sin, std::cos, INFINITY
#include <cstdint>    // integers with an exact size: uint8_t, uint32_t, uint64_t
#include <cstdio>     // std::printf, std::puts
#include <cstdlib>    // std::atoi
#include <fstream>    // std::ofstream, for writing files
#include <vector>     // std::vector, an array that can be any size

/*
================================================================================
 PART 1: Vec3, OUR BASIC BUILDING BLOCK
================================================================================

 A Vec3 is three floats. We use it for three different things:
   - a position   (where something is)
   - a direction  (which way something points)
   - a colour     (x = red, y = green, z = blue)

 STRUCT
   A struct groups values into one new type. The three floats sit side by side in
   memory. A float is 4 bytes, so a Vec3 is 12 bytes.

 CURLY BRACES
   {1, 2, 3} fills in the parts of a struct, in the order they are written in the struct.
   So as a Vec3 it means x = 1, y = 2, z = 3. If the compiler already knows which type is
   needed, we can leave the name out. That is why "return {...};" works in a function that
   returns a Vec3. Where it cannot know, we write the name: Vec3{0.9f, 0.9f, 0.9f}.
   Braces can sit inside braces. In main, {{0, 1.4f, 7}, direction} is a Ray: the inner
   braces are its origin, and the second value is its dir.

 LETTERS AFTER NUMBERS
   The f in 0.6f means "this is a float" (4 bytes). Without it, C++ makes a double, which is
   8 bytes and more exact, but we do not need that here. The u in 747796405u means
   "unsigned": a whole number type that has no negative values.

 OPERATOR OVERLOADING
   C++ lets us decide what + - * mean for our own types. Without it we would write
   add(a, mul(b, t)). With it we write a + b * t, which looks like the math.
   There are two versions of operator* below. The compiler chooses one by looking at
   the types: Vec3 * Vec3, or Vec3 * float. That is called overload resolution, and
   it happens while compiling, so it costs nothing when the program runs.

 PASS BY VALUE
   "Vec3 a" means the function gets its own copy. Copying 12 bytes is very cheap.

 INLINING
   These functions run hundreds of millions of times. Calling a function has a small
   cost, so the optimizer usually pastes tiny functions like these straight into the
   place that calls them. This is one reason Release builds are far faster than Debug
   builds, where that is normally turned off.
*/
struct Vec3 { float x, y, z; };

// Adding: start at a, then move by b. Also used to add two amounts of light.
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

// Subtracting: a - b is the arrow that goes FROM b TO a. We use this a lot.
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

// Multiplying part by part. This one is for colours: white light (1, 1, 1) hitting a
// red surface (0.85, 0.2, 0.15) leaves as (0.85, 0.2, 0.15). Each part of the
// surface colour says what share of that light is reflected.
Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

// Scaling: makes an arrow longer or shorter, or a colour brighter or darker.
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

/*
================================================================================
 PART 2: DOT PRODUCT AND NORMALIZING
================================================================================

 DOT PRODUCT
   It takes two arrows and gives one number:

       dot(a, b) = length(a) * length(b) * cos(angle between them)

   What the sign tells you:
       positive : they point in roughly the same direction
       zero     : they are at a right angle
       negative : they point in roughly opposite directions

   Two special cases do most of the work in this file:
     1. dot(v, v) is the length of v, squared. (The angle is 0, and cos 0 = 1.)
        This is Pythagoras in 3D: x*x + y*y + z*z.
     2. If d has length 1, then dot(v, d) says how far v goes along direction d.
        Think of it as the shadow that v casts onto the line of d. This is called a
        projection, and hitSphere depends on it.
*/
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

/*
 NORMALIZING
   This keeps the direction but makes the length exactly 1, apart from tiny rounding.
   We divide by the length, and the length is sqrt(dot(v, v)).

   Speed note: the code does one division and three multiplications, instead of three
   divisions. On a CPU, division and square root are several times slower than
   multiplication.

   Danger: if v is (0, 0, 0), this divides by zero and the result is garbage. The
   function does not check. It is the caller's job never to pass a zero vector. A rule
   like that is called a precondition.
*/
Vec3 normalize(Vec3 v) { return v * (1.0f / std::sqrt(dot(v, v))); }

/*
================================================================================
 PART 3: THE SCENE, AND HOW IT SITS IN MEMORY
================================================================================

 RAY
   A ray is a start point and a direction. Every point on it can be written as

       point(t) = origin + dir * t        with t >= 0

   Because dir has length 1, t is the real distance travelled. "dir always has length
   1" is an invariant: a fact that all of the code must keep true. hitSphere gives
   wrong answers if it is ever broken.
*/
struct Ray { Vec3 origin, dir; };  // dir always has length 1

/*
 SPHERE
   color : the share of light it reflects, from 0 (none) to 1 (all) for red, green, blue
   glow  : light it gives off by itself. It is (0, 0, 0) for everything but the lamp.
           It can be bigger than 1, because a light can be as bright as we like.
*/
struct Sphere { Vec3 center; float radius; Vec3 color, glow; };

/*
 STD::VECTOR
   An array whose size is chosen while the program runs. "std::" means that the name comes
   from the C++ standard library. The type inside < > says what the array holds, so
   std::vector<Sphere> is an array of spheres. A type with a blank to fill in like this is
   called a template.
   The elements sit next to each other in memory, one straight after the other. That is
   great for speed, because of...

 THE CACHE
   Main memory is slow. Getting a value from it can take a few hundred CPU cycles. So
   the CPU keeps recently used data in small, fast memories called caches. It does not
   fetch single bytes. It fetches blocks of 64 bytes, called cache lines. If the next
   thing you need is right beside the last thing, it is probably already there.

   One Sphere is 12 + 4 + 12 + 12 = 40 bytes, so all 5 take 200 bytes. That is only
   about 4 cache lines, so our whole scene always stays in the fastest cache. With a
   big 3D model this will no longer be true, and memory will become our main enemy.

 ARRAY OF STRUCTS
   This layout (sphere, sphere, sphere...) is called "array of structs". To test for a
   hit we only need center and radius: 16 of the 40 bytes. The colours come along for
   the ride and waste cache space. The other choice, "struct of arrays", keeps all the
   centers together, all the radii together, and so on. It is also what AVX2 likes. AVX2
   is a set of CPU instructions that do the same math on 8 floats at once. It works best
   when those 8 floats, for example 8 radii, sit side by side in memory. We will come back
   to this when we get to optimizing.

 GLOBAL AND CONST
   scene is global: any function below can see it, and it is built before main starts.
   Global data that can change is risky, because any code may change it at any time.
   This one is const, so nobody can. That will also matter with threads: many threads
   can safely READ the same data at once, as long as nobody writes to it.

 WHERE THINGS ARE
   x goes right, y goes up, and the camera looks towards -z (into the screen).
   The ground is just a huge ball. Its top touches y = 0, and it is so big that it
   looks flat near the camera. That saves us from writing a second kind of shape.
*/
const std::vector<Sphere> scene = {
    //  center          radius  color                  glow
    {{0, -1000, 0}, 1000, {0.6f, 0.6f, 0.6f}, {0, 0, 0}},      // ground
    {{-2.1f, 1, 0}, 1, {0.85f, 0.2f, 0.15f}, {0, 0, 0}},       // red
    {{0, 1, 0}, 1, {0.85f, 0.85f, 0.85f}, {0, 0, 0}},          // white
    {{2.1f, 1, 0}, 1, {0.15f, 0.3f, 0.85f}, {0, 0, 0}},        // blue
    {{1.0f, 0.4f, 1.5f}, 0.4f, {0, 0, 0}, {6.0f, 4.0f, 2.0f}}, // lamp
};

/*
================================================================================
 PART 4: RANDOM NUMBERS
================================================================================

 A computer follows exact steps, so it cannot simply "be random". Instead we use a
 pseudo-random generator: a formula whose results look random, but which always gives
 the same results from the same starting value (the seed).

 That is a good thing here. The same seeds give exactly the same picture every time.
 So if we optimize something and the picture is still exactly the same, that is strong
 proof that we only changed the speed.

 If the picture does change, we must find out why. It may be a bug, but there are two
 harmless reasons too:
   - The new code uses fewer random numbers. Then all the later ones shift along.
   - The new code does float math in a different order. That can change the last digit, and
     a tiny change can send a path somewhere else.
 In both cases the grain looks different, but the average brightness stays the same.

 THE STATE
   The generator remembers one 32-bit number called state. Each call does two things:

   1. MOVE THE STATE
          state = state * A + C
      This is a "linear congruential generator" (LCG). uint32_t holds only 32 bits, so
      when the result is too big, the extra top bits are dropped. This is the same as
      taking the remainder after dividing by 2^32. For unsigned integers C++ promises
      this wrap-around. For signed integers, overflow is "undefined behaviour", which
      means the program is broken and anything may happen. That is why we use unsigned.

      With these constants, the state visits all 2^32 values (about 4.3 billion) before
      it repeats.

   2. SCRAMBLE A COPY OF IT
      An LCG alone has weak low bits. The very lowest bit just goes 0, 1, 0, 1, 0, 1...
      So we mix the bits before using them:
          x >> n   moves the bits of x right by n places
          a ^ b    XOR: each result bit is 1 only where the two bits are different
          * big    spreads low bits up into the higher ones
      The first shift distance comes from the top 4 bits of the state itself, so it
      keeps changing. The whole recipe is a member of the "PCG" family of generators.

 FROM INTEGER TO FLOAT
   A float can store every whole number up to 2^24 exactly, but not every one above
   that. So we keep the best 24 bits (>> 8 throws away 8 of the 32) and divide by 2^24,
   which is 16777216. The biggest possible result is (2^24 - 1) / 2^24, which is just
   below 1. So the result can be 0 but never 1.

 A FUNCTION INSIDE A STRUCT
   next() is a member function. It can read and change the state of the Rng it is
   called on. Keeping data together with the code that manages it is called
   encapsulation.

 NOT FOR SECRETS
   This is fast, but easy to predict. Never use it for passwords or keys.
*/
struct Rng {
    uint32_t state;
    float next() {  // 0 <= result < 1
        state = state * 747796405u + 2891336453u;                             // 1. move
        uint32_t v = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;   // 2. scramble
        return float(((v >> 22) ^ v) >> 8) * (1.0f / 16777216.0f);            // end of 2, then to 0..1
    }
};

/*
================================================================================
 PART 5: A FAIR RANDOM DIRECTION
================================================================================

 We want a random point on the surface of a ball of radius 1, where every patch of the
 surface is equally likely.

 THE TRAP
   The obvious idea is to pick a random latitude and longitude. That is wrong. Circles
   of latitude are small near the poles and big at the equator, so the points would
   bunch up at the poles.

 THE FIX
   Archimedes discovered that if you cut a ball into slices of equal thickness, every
   slice has the same area of skin, whether it comes from the middle or the end.
   So choosing the height z evenly between -1 and 1 is fair. Then we choose an angle
   evenly around the circle at that height.

   How big is that circle? Points on the ball satisfy x*x + y*y + z*z = 1, so its
   radius is r = sqrt(1 - z*z). And (r * cos(angle), r * sin(angle)) walks around it.

 RADIANS
   sin and cos want radians. A full turn is 2 * pi = 6.2831853.

 std::max(0.0f, ...)
   This is a safety belt. The square root of a negative number gives NaN ("not a
   number"), and any math done with NaN gives NaN again, so it spreads. If rounding ever
   pushed 1 - z*z slightly below zero, we would get a broken pixel.

 PASS BY REFERENCE
   "Rng& rng" has an &, so the function works on the caller's own Rng, not on a copy.
   We need that, because next() must move the real state forward. With a copy, every
   call would start from the same state and return the same "random" direction.
*/
Vec3 randomDirection(Rng& rng) {
    float z = 1 - 2 * rng.next();                    // height, evenly between -1 and 1
    float angle = 6.2831853f * rng.next();           // how far around the circle
    float r = std::sqrt(std::max(0.0f, 1 - z * z));  // radius of the circle at height z
    return {r * std::cos(angle), r * std::sin(angle), z};
}

/*
================================================================================
 PART 6: DOES A RAY HIT A SPHERE?
================================================================================

 This is the most important function for speed. The program runs it about 230 million
 times for one picture at 64 samples per pixel.

 THE IDEA
   Find the point M on the ray's line that is closest to the center C. If M is outside
   the ball, the ray misses. If not, step back from M to find where the ray goes in.

       origin           near           M           far
         o---------------|-------------+------------|--------->  ray
                         |<---- h ---->|
                                       |
                                       |  offset
                                       |
                                       C  (center)

 STEP BY STEP
   toCenter = the arrow from the ray's origin to C
   middle   = how far along the ray M is. This is the projection from Part 2, and it
              only works because dir has length 1.
   offset   = the arrow from M to C. It is at a right angle to the ray.

   Now look at the triangle with corners M, "near" and C. It has a right angle at M.
   Its long side goes from C to a point on the ball's surface, so its length is the
   radius. Pythagoras gives:

       h*h + length(offset)^2 = radius^2
       h*h = radius^2 - length(offset)^2          (this is h2 in the code)

   If h2 is negative, the offset is longer than the radius: the ray misses.
   Otherwise the ray crosses the surface at two distances: middle - h and middle + h.

 WHICH OF THE TWO?
   Take the nearer one if it is in front of us. If it is behind us, but the far one is in
   front, then we are inside the ball, so take the far one. If both are behind us, the
   ball is behind us, and that is a miss.

 EARLY EXIT
   We return as soon as we know it is a miss, before the slow square root. Checking the
   cheap things first is one of the oldest tricks for fast code.

 FLOATING POINT ERROR, AND WHY tooClose EXISTS
   A float has only about 7 correct digits. When a path bounces, its new start point
   should be exactly on the surface, but rounding puts it slightly inside or outside. The
   next ray could then hit the same surface again, a tiny distance away. The path would
   bounce twice in the same spot, and lose light to the same surface twice.

   This well-known bug is called "shadow acne", because in many renderers it shows up as
   dark specks. Here it looks different. Each pixel is the average of many random paths, so
   the specks blend together, and every surface just looks too dark. That is a nastier bug,
   because the picture still looks clean. Without tooClose, about half of the bounces on the
   ground hit the ground again straight away, and it loses about a quarter of its light.

   So we ignore hits closer than 0.001. Why that number? The error grows with the size of the
   numbers. The ground's center is 1000 away, and floats near 1000 are about 0.00006 apart, so
   the ground needs a much bigger safety gap than the small balls. The price is that we
   cannot handle details smaller than 0.001.

 WHY NOT USE THE QUADRATIC FORMULA FROM SCHOOL?
   Most textbooks put the ray into the sphere's equation and solve for t. That is the same
   math on paper, but not on a computer. Think of a ball of radius 1 that is 1000 away. The
   textbook way works out distance^2 - radius^2, which is 1,000,000 - 1. Floats near
   1,000,000 are about 0.06 apart, so the size of the ball nearly drowns in the rounding.
   Subtracting two huge numbers that are nearly equal wipes out most of the correct digits.
   That is called catastrophic cancellation.

   Our way works out the offset first. When a ray hits, the offset is never longer than the
   radius, so for a small ball the numbers stay small and keep their digits. It does not help
   with our giant ground: there radius^2 is itself 1,000,000, so both ways are about equally
   exact.

 CONST REFERENCE
   "const Sphere& s" means: use the caller's sphere without copying its 40 bytes, and
   promise not to change it.

 RETURNING 0 FOR A MISS
   A real hit is always further than 0.001, so 0 is free to mean "no hit". A special
   value like this is called a sentinel.
*/
// Distance along the ray to the sphere, or 0 if it misses.
float hitSphere(const Sphere& s, const Ray& ray) {
    const float tooClose = 1e-3f;  // stops a bounce from hitting its own surface
    Vec3 toCenter = s.center - ray.origin;
    float middle = dot(toCenter, ray.dir);
    Vec3 offset = toCenter - ray.dir * middle;
    float h2 = s.radius * s.radius - dot(offset, offset);
    if (h2 < 0) return 0;                              // passes beside the ball
    float h = std::sqrt(h2);
    if (middle - h > tooClose) return middle - h;      // the near side is in front of us
    if (middle + h > tooClose) return middle + h;      // we are inside: use the far side
    return 0;                                          // the ball is behind us
}

/*
================================================================================
 PART 7: THE SKY
================================================================================

 If a ray hits nothing, it flies off into the sky. The sky is also a light: it lights
 most of this scene.

 LINEAR INTERPOLATION ("lerp")
   This blends smoothly between two values:   A * (1 - t) + B * t
   t = 0 gives A, t = 1 gives B, and t = 0.5 gives the point halfway between them.

   dir.y goes from -1 (straight down) to 1 (straight up). Adding 1 and halving turns
   that into 0 to 1. So we blend from pale grey low down to blue high up.

 This is a "pure function": the result depends only on the input, and it changes nothing
 else. Pure functions are easy to test, and safe to run on many threads.
*/
Vec3 sky(Vec3 dir) {
    float t = 0.5f * (dir.y + 1);
    return Vec3{0.9f, 0.9f, 0.9f} * (1 - t) + Vec3{0.35f, 0.55f, 0.9f} * t;
}

/*
 Counts every ray, so that we can report rays per second. It needs 64 bits, because a
 32-bit counter would overflow after about 4.3 billion rays.

 A warning for later: this is global data that changes. With threads, two of them could use
 it at the same time. If at least one of them writes, and nothing coordinates them, that is
 called a data race, and in C++ it is undefined behaviour. A typical result: both read 100,
 both add 1, and both write back 101, so one ray is lost. We must fix this in the threads
 step.
*/
uint64_t rayCount = 0;

/*
================================================================================
 PART 8: FOLLOWING ONE PATH OF LIGHT
================================================================================

 This is the heart of the program. It answers one question: "how much light arrives at
 the camera along this ray?"

 THE PHYSICS
   The light leaving a point = the light it gives off itself
                             + the light arriving from every direction, times the share
                               that is reflected towards us.

   This is called the rendering equation. The hard part is "arriving from every
   direction". There are endless directions, and the light from each one depends on other
   points, which depend on more points, and so on. It is a recursive problem.

 MONTE CARLO
   We cannot check endless directions. So we pick ONE at random, follow it, and repeat the
   whole thing many times. The average gets closer and closer to the true answer. It works
   like an opinion poll: you ask some people at random, not everybody.

 TWO VARIABLES CARRY THE WHOLE IDEA
   light      : the light collected so far
   throughput : the share of light that survives all the bounces up to now.
                It starts at 1, which means that nothing has been lost yet.

   Example: the ray hits the white ball (0.85), then the ground (0.6), then the sky.
       start              throughput = 1
       after white ball   throughput = 1 * 0.85   = 0.85
       after ground       throughput = 0.85 * 0.6 = 0.51
       reaches the sky    result = 0.51 * the sky's colour
   (Really this is done for red, green and blue separately.)

 A LOOP INSTEAD OF RECURSION
   You could write this so that trace calls itself for each bounce. A loop does the same
   job without keeping a stack of unfinished function calls. We can do this because
   throughput already remembers everything we need from the earlier bounces.

 WHY WE STOP AFTER 8 BOUNCES
   Without a limit, a path could bounce for a very long time. By then it usually carries
   little light, so we stop. The light we ignore makes the picture very slightly too dark.
   A small, steady error like this is called bias. Random error is called noise. Noise
   shrinks when you add more samples. Bias does not.

 FINDING THE NEAREST HIT
   The ray may cross several balls, but we only see the closest one. So we test every ball
   and keep the smallest distance found so far. This is a linear search. "nearest" starts
   at infinity, so any real hit beats it.

   It takes N tests for N objects, written O(N) in Big-O notation. That is fine for 5 balls
   and hopeless for 69,000 triangles. In step 3 we will build a tree of boxes (a BVH). For
   typical scenes, it brings this down to roughly O(log N).

   The total work for a picture is about:
       width * height * samples * rays per path * objects

 THE MATTE BOUNCE
   The normal is the direction that points straight out of the surface. For a ball, that is
   the arrow from the center to the hit point, divided by the radius to make its length 1.

   A matte surface (like chalk or paper) scatters light in all directions. But light that
   arrives at a low angle is spread over a larger area, so it counts for less. The exact
   amount is the cosine of the angle from the normal. This is Lambert's cosine law.

   We could pick directions evenly and then multiply by that cosine. But then we would
   spend many rays on directions that hardly matter. Instead, we pick important directions
   MORE OFTEN, in exact proportion to the cosine. The two effects cancel out, which is why
   there is no cosine anywhere in the code, only "times color". This trick is called
   importance sampling, and it gives less noise for the same number of rays.

   How do we pick with cosine odds? Take the normal, and add a random arrow of length 1:

                 . - .
               /       \
              |    N    |
               \   ^   /
                 ' | '
       ------------P------------  surface

   The sum ends somewhere on a ball of radius 1 that touches the surface at the hit point P.
   Directions near the normal N come up more often than directions along the surface: half of
   them are within 45 degrees of N, where an even choice would give only 29%. It turns out
   that they follow the cosine exactly.

   If the random arrow were exactly opposite to the normal, the sum would be (0, 0, 0), and
   normalize would break (see its precondition in Part 2). Making the random arrow 0.999
   long prevents that. It changes the odds by a tiny amount that you cannot see.

 POINTERS
   "const Sphere* hit" holds the address of a sphere, or nullptr for "none yet".
       &s           the address of s
       hit->color   the color of the sphere that hit points to
       !hit         true when hit is nullptr, so "if (!hit)" means "if we hit nothing"
   A pointer fits here and a reference does not, because a reference can never be "none",
   and it can never be switched to refer to a different sphere.
*/
// Follow one path of light backwards, from the camera to wherever the light came from.
Vec3 trace(Ray ray, Rng& rng) {
    const int maxBounces = 8;
    Vec3 light = {0, 0, 0};
    Vec3 throughput = {1, 1, 1};  // how much light survives the bounces so far

    // bounce 0 is the ray from the camera, so there are at most 1 + 8 = 9 rays per path.
    for (int bounce = 0; bounce <= maxBounces; bounce++) {
        rayCount++;

        // 1. Find the closest ball that this ray hits.
        const Sphere* hit = nullptr;
        float nearest = INFINITY;
        for (const Sphere& s : scene) {  // "for each sphere s in scene", without copying it
            float t = hitSphere(s, ray);
            if (t > 0 && t < nearest) { nearest = t; hit = &s; }
        }

        // 2. It hit nothing, so it reached the sky. This path is finished.
        if (!hit) return light + throughput * sky(ray.dir);

        // 3. Collect any light this ball gives off, then lose some light to its colour.
        //    The order matters: glow leaves the surface directly, so the surface's own
        //    colour must not dim it.
        light = light + throughput * hit->glow;
        throughput = throughput * hit->color;

        // 4. Work out where we are, and which way the surface faces.
        Vec3 point = ray.origin + ray.dir * nearest;
        Vec3 normal = (point - hit->center) * (1 / hit->radius);

        // 5. Bounce: the next time around the loop follows this new ray.
        // Matte bounce: directions near the normal are more likely (cosine rule).
        // 0.999 keeps the sum from ever being exactly zero.
        ray = {point, normalize(normal + randomDirection(rng) * 0.999f)};
    }
    return light;  // out of bounces: return what we collected so far
}

/*
================================================================================
 PART 9: SAVING THE PICTURE AS A FILE
================================================================================

 A file is just a row of bytes. A file format is an agreement about what each byte means.
 BMP is old and wastes space, but it is so simple that we need no library.

 WHAT IS IN A BMP FILE
   bytes 0 to 53 : the header (what kind of file, how wide, how tall...)
   the rest      : the pixels, 3 bytes each

 The header fields we fill in (everything else stays 0):
   byte 0   "BM"            marks the file as a BMP
   byte 2   file size
   byte 10  where the pixels start (54, right after the header)
   byte 14  size of the second part of the header (40)
   byte 18  width
   byte 22  height
   byte 26  two 16-bit numbers: 1 colour plane, and 24 bits per pixel
   byte 34  size of the pixel data

 LITTLE-ENDIAN
   A 32-bit number takes 4 bytes. BMP stores the smallest part first. Example: the width
   800 is 0x00000320 in hexadecimal, so it is stored as 20 03 00 00.
   put() does this. "v >> (8 * i)" moves the byte we want down to the bottom, and uint8_t()
   keeps only the lowest 8 bits.

 PACKING TWO NUMBERS INTO ONE
   Byte 26 starts a 16-bit 1, followed by a 16-bit 24. "24 << 16" moves 24 into the upper
   half of a 32-bit number, and "| 1" sets the lower half. One put() then writes them both.

 PADDING
   In a BMP, every row must take a multiple of 4 bytes. (width * 3 + 3) / 4 * 4 rounds up to
   the next multiple of 4. It works because dividing integers throws away the remainder.
   Example with a width of 5: 15 bytes. (15 + 3) / 4 = 4, and 4 * 4 = 16.

 LAMBDAS
   put and toByte are small functions without a name of their own, stored in variables.
   [&] means "may use the variables around it by reference", so put can write into header.
   [] means "uses nothing from around it".

 FROM LIGHT TO SCREEN COLOURS
   Our light values can be any number from 0 up. A byte holds only 0 to 255. toByte does:
     1. clamp   anything above 1 becomes 1. This is why the lamp looks pure white, even
                though its glow is orange (6, 4, 2).
     2. sqrt    screens do not show values evenly: half the number gives much less than half
                the light. Taking the square root first roughly cancels that out. It is a
                cheap version of what is called gamma correction. Without it, the picture
                would look far too dark.
     3. * 255   stretch to the range of a byte
     4. + 0.5   converting to an integer cuts off the decimals. Adding 0.5 first makes it
                round to the nearest whole number instead.

 A POINTER INTO AN ARRAY
   p holds the address of the first byte of one pixel. p[0] is that byte, p[1] is the next
   byte in memory, and p[2] is the one after that. So a pointer can be used like an array that
   starts at that address. C++ does not check that we stay inside the real array. That is our
   job. In the same way, data.data() gives the address of the first byte in the vector, and
   that is where write() starts reading.

 A 2D PICTURE IN 1D MEMORY
   Memory is one long line. We store row 0, then row 1, and so on, which is called
   row-major order. So the pixel (x, y) is at index  y * width + x.

 RAII
   file is an object that owns an open file. When it goes away at the end of the function,
   it closes the file by itself. Tying a resource to the life of an object is called RAII,
   and it is one of the most important ideas in C++. std::vector does the same thing with
   memory, which is why there is no "delete" in this program.
   So why do we still call close()? Because some write errors only show up when the file is
   closed (a full disk, for example), and we want to check for that with good().
*/
bool saveBmp(const char* path, const std::vector<Vec3>& pixels, int width, int height) {
    const uint32_t rowSize = (width * 3 + 3) / 4 * 4;  // BMP rows are padded to 4 bytes
    const uint32_t dataSize = rowSize * height;

    uint8_t header[54] = {'B', 'M'};  // the bytes we do not list are set to 0
    auto put = [&](int at, uint32_t v) { for (int i = 0; i < 4; i++) header[at + i] = uint8_t(v >> (8 * i)); };
    put(2, 54 + dataSize); put(10, 54); put(14, 40);
    put(18, width); put(22, height); put(26, 1 | (24 << 16)); put(34, dataSize);

    std::vector<uint8_t> data(dataSize);
    auto toByte = [](float v) { return uint8_t(std::sqrt(std::clamp(v, 0.0f, 1.0f)) * 255 + 0.5f); };
    for (int y = 0; y < height; y++) {  // BMP stores the bottom row first
        for (int x = 0; x < width; x++) {
            Vec3 c = pixels[(height - 1 - y) * width + x];
            uint8_t* p = &data[y * rowSize + x * 3];
            p[0] = toByte(c.z); p[1] = toByte(c.y); p[2] = toByte(c.x);  // blue, green, red
        }
    }

    // std::ios::binary matters on Windows. Without it, every byte with the value 10 would be
    // treated as a line ending and written as two bytes, which would ruin the picture.
    // reinterpret_cast says "treat this memory as plain chars", which is what write() wants.
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(header), sizeof(header));
    file.write(reinterpret_cast<const char*>(data.data()), dataSize);
    file.close();
    return file.good();  // true only if opening, writing and closing all worked
}

/*
================================================================================
 PART 10: MAIN, WHERE THE PROGRAM STARTS
================================================================================

 COMMAND LINE ARGUMENTS
   argc is how many words were typed, and argv holds the words. argv[0] is normally the
   program's name, so argv[1] is the first real argument. "a ? b : c" means "if a, then b,
   otherwise c". std::atoi turns text into a number, and gives 0 for text like "hello", which
   the check on the next line then catches.

 THE CAMERA
   The camera sits at (0, 1.4, 7) and looks towards -z. Imagine a window in front of it,
   divided into pixels. For each pixel, we shoot a ray through that spot in the window.

     u : left to right, from -1.78 to 1.78  (800 / 450 = 1.78, the shape of the picture)
     v : top to bottom, from 1 to -1        (y counts down the screen, but up in the world,
                                             so we flip it)
     - 0.15 : moves the window down a little, so that we see more of the ground
     -2.8   : how far away the window is. Further away means a narrower view, so it zooms
              in. Here we see an angle of about 39 degrees from top to bottom.

   How u is worked out: x plus a random part goes from 0 to 800. Times 2, minus 800, gives
   -800 to 800, so 0 is now the middle. Dividing by 450 gives -1.78 to 1.78. We divide by the
   height for both u and v, so that a pixel is the same size in both directions. Otherwise
   the balls would look stretched.

   Together, {u, v - 0.15f, -2.8f} is the arrow from the eye to that spot in the window.
   normalize makes its length 1 without changing where it points, because every ray in this
   program must have a direction of length 1 (see Part 3).

 ANTI-ALIASING
   If every ray went through the exact center of its pixel, each edge would look like a
   staircase. Adding a random number from 0 to 1 to x and y spreads the rays over the whole
   pixel. A pixel on an edge then gets a mix of both sides, and looks smooth.

 WHY WE NEED MANY SAMPLES
   One sample is one path of light. A path bounces in random directions, so two paths through
   the same pixel can bring back very different amounts of light. That random difference shows
   up as grain in the picture, and we call it noise. To reduce it, we follow many paths, add
   them up in sum, and divide by how many there were. (Part 8 explains why this gives the right
   answer. Look for "Monte Carlo".)

   The noise shrinks with the square root of the number of samples. For half the noise you
   need 4 times as many samples. For a tenth of the noise, 100 times as many. This is why
   path tracing is slow, and why speed matters so much.

 WHY 1.0f / samples AND NOT 1 / samples
   samples is a whole number. In C++, a whole number divided by a whole number gives a whole
   number, and the decimals are thrown away. So 1 / 64 is 0, and the whole picture would be
   black. 1.0f is a float, so 1.0f / 64 gives 0.015625, which is what we want.

 A SEED FOR EACH PIXEL
   Each pixel starts its own generator, seeded with its own index. No pixel depends on any
   other pixel, so they could be done in any order and the picture would be exactly the same.
   A problem like that is called "embarrassingly parallel", and it will make the threads step
   much easier.
   The index is multiplied by a large odd number (close to 2^32 divided by the golden ratio).
   This spreads the seeds over the whole 32-bit range, instead of using 0, 1, 2, 3... And
   because the number is odd, no two pixels can get the same seed. It is an extra safety step:
   the scrambling in next() already makes pixels that are side by side look unrelated.

 STD::VECTOR<VEC3> PIXELS
   800 * 450 = 360,000 pixels of 12 bytes each, about 4.3 MB. That is too big to put safely in
   a normal local array: those live on the stack, which is only 1 MB by default on Windows.
   A vector keeps its data on the heap, where there is far more room.
   We also go through it row by row, in the same order as it is stored in memory. That is the
   friendliest order for the cache.

 TIMING
   steady_clock only ever moves forward. The normal system clock can jump, for example when
   the computer corrects its time, so it is a bad choice for measuring. We stop timing before
   saving the file, because we want to measure the tracing and not the disk.
   The end time minus the start time gives a length of time. duration<double> turns it into
   seconds with decimals, and count() takes the plain number out of it.
*/
int main(int argc, char** argv) {
    const int width = 800, height = 450;
    const int samples = argc > 1 ? std::atoi(argv[1]) : 64;  // paths per pixel
    if (samples < 1) { std::puts("usage: path_tracer [samples per pixel]"); return 1; }

    std::vector<Vec3> pixels(width * height);
    auto start = std::chrono::steady_clock::now();  // "auto": the compiler works out the type
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            Rng rng{uint32_t(y * width + x) * 2654435761u};
            Vec3 sum = {0, 0, 0};
            for (int i = 0; i < samples; i++) {
                // A random spot inside the pixel gives smooth edges.
                float u = (2 * (x + rng.next()) - width) / height;
                float v = 1 - 2 * (y + rng.next()) / height;
                sum = sum + trace({{0, 1.4f, 7}, normalize({u, v - 0.15f, -2.8f})}, rng);
            }
            pixels[y * width + x] = sum * (1.0f / samples);  // the average of all the paths
        }
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    // Returning 1 tells whoever started the program that it failed. 0 means success, and it
    // is what main returns by itself when it reaches the end.
    if (!saveBmp("render.bmp", pixels, width, height)) { std::puts("could not write render.bmp"); return 1; }
    std::printf("%dx%d, %d samples: %.3f s, %.1f million rays, %.2f million rays/s\n",
                width, height, samples, seconds, rayCount / 1e6, rayCount / 1e6 / seconds);
}

/*
================================================================================
 PART 11: TEST YOURSELF
================================================================================

 Try to answer these before you look at the answers below.

   1. Why must ray.dir have length 1 in hitSphere?
   2. What would the picture look like if tooClose were 0?
   3. You render with 64 samples and want a quarter of the noise. How many samples do you
      need?
   4. In randomDirection, what goes wrong if you write "Rng rng" instead of "Rng& rng"?
   5. The lamp's color is (0, 0, 0). What is throughput after a path hits the lamp? Is there
      any point in following that path further? What does the code do now?
   6. If the scene had 10 balls instead of 5, would each ray take twice as long?




 ANSWERS

   1. Without it, the dot product no longer gives a real distance, so middle, offset and h
      are all wrong.
   2. Too dark, with colours that are too strong. Many bounces would hit the surface they
      just left, and lose light to it twice. You might expect dark specks, but averaging many
      paths blends them together. Try it: set tooClose to 0 and compare the two pictures.
   3. 16 times as many: 64 * 16 = 1024, because sqrt(16) = 4.
   4. It would change a copy. The real state would not move, so the next random numbers would
      repeat the ones that were just used.
   5. It is (0, 0, 0), so nothing found later can add any light. There is no point in going
      on, but the code does so anyway. Those rays are pure waste, and removing them would be
      a good first optimization to try and measure. The grain will change a little, because
      later paths then get different random numbers. The average brightness must not change.
   6. No. The number of ball tests doubles, because the search is O(N). But when we measured
      it, each ray took only about 1.3 to 1.4 times as long. The other work (random directions,
      square roots, the sky) stays the same however many balls there are. O(N) tells you what
      happens when N gets big: with thousands of balls the tests take nearly all of the time,
      and then twice the balls really is about twice the time. This is why we measure instead
      of guessing.
================================================================================
*/

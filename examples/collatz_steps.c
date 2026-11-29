// Freestanding Collatz stopping time (3n+1 / n/2)
int collatz_steps(int n) {
    int steps = 0;
    while (n > 1) {
        if ((n % 2) == 0) {
            n = n / 2;
        } else {
            n = 3 * n + 1;
        }
        steps = steps + 1;
    }
    return steps;
}

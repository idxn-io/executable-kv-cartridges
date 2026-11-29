// Freestanding LCG hash (6-step linear congruential mixer mod 256)
int lcg_hash(int seed, int rounds) {
    int x = seed;
    int i = 0;
    while (i < rounds) {
        x = (x * 5 + 1) % 256;
        i = i + 1;
    }
    return x;
}

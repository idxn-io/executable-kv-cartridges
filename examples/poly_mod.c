// Freestanding modular polynomial evaluator
int poly_mod(int x, int k) {
    int acc = 1;
    int i = 0;
    while (i < k) {
        acc = (acc * x + 3) % 97;
        i = i + 1;
    }
    return acc;
}

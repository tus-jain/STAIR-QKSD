from stair_qksd.stair import z_margin


def main():
    print("z_M: " + ", ".join(f"M={M} {z_margin(M):.4f}" for M in (10, 16, 32, 64)))
    for B in (5, 10, 15, 25, 50, 100):
        print(f"Student-t margin, B={B}: " + ", ".join(f"M={M} {z_margin(M, B=B):.4f}" for M in (10, 16, 32, 64)))


if __name__ == "__main__":
    main()

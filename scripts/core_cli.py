"""Retired replay entry point; compile authored IR using the supported compiler."""
import sys

def main():
    print('Historical replay/regress/resume commands are archived under archive/pre-m7-legacy. Use image2ppt compile/compose for authored IR or product.native_synthesis for reconstruction.', file=sys.stderr)
    return 2

if __name__ == '__main__':
    raise SystemExit(main())

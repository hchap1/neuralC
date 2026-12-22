
{ pkgs, ... }:

{
  packages = [
    pkgs.gcc
    pkgs.gnumake
    pkgs.clang-tools
  ];

  scripts.run.exec = ''
    mkdir -p bin

    echo "Compiling..."
    gcc -Wall -Wextra -O2 -std=c11 \
      src/*.c \
      -o bin/neural-network \
      -lm

    if [ $? -eq 0 ]; then
      echo "Running..."
      ./bin/neural-network
    else
      echo "Compilation failed."
      exit 1
    fi
  '';
}

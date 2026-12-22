# Stage 1: Build the Rust project using the official Rust image
FROM rust:1-bookworm@sha256:ee8a3230f0354f37138a93947f3e75893448215e160623e125340aa2da114b1d as builder

# Install required dependencies for building
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /app

# Copy the project files into the container
COPY . .

# Build the project in release mode
RUN cargo build --release

# Stage 2: Create a minimal image using distroless for running the app
FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f

# Create app directory
WORKDIR /app

# Copy the built executable from the builder stage
COPY --from=builder /app/target/release/{{ cookiecutter.project_slug }} /app/

USER nonroot:nonroot

# Run the binary
CMD ["./{{ cookiecutter.project_slug }}"]

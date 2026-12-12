FROM busybox:1.36.1-uclibc AS healthcheck-tools
FROM qdrant/qdrant:v1.12.1

# The pinned Qdrant image is based on debian:12-slim and installs only
# ca-certificates, tzdata and libunwind8; it contains no HTTP probe binary.
# Copy a static BusyBox build so the probe does not depend on the target image's
# glibc version or dynamic linker.
COPY --from=healthcheck-tools /bin/busybox /usr/local/bin/busybox

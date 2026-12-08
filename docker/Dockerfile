# Build from the top folder of the repository, so that the image holds the
# version of supereeg in this checkout:
#
#     docker build -f docker/Dockerfile -t supereeg .

# pull a slim Python image
FROM python:3.12-slim

# copy what is needed to install the package
COPY pyproject.toml README.md LICENSE /opt/supereeg/
COPY supereeg /opt/supereeg/supereeg

# install supereeg! (and jupyter)
RUN python -m pip install --no-cache-dir /opt/supereeg jupyter

# expose port for jupyter
EXPOSE 8888

# set entrypoint for terminal
ENTRYPOINT ["/bin/bash"]

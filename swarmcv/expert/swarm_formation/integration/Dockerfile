# Project-owned integration image. The upstream reproduction image remains
# untouched and the upstream checkout is never edited.
ARG UPSTREAM_IMAGE=swarmcv/swarm-formation:967a4bdfae94
FROM ${UPSTREAM_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root

# patch(1) applies the checked-in, reviewable triangle-only change to the
# container copy of upstream source. No source in downloads/ is writable here.
RUN apt-get update \
    && apt-get install -y --no-install-recommends patch \
    && rm -rf /var/lib/apt/lists/*

COPY patches/0001-add-triangle-formation.patch /tmp/0001-add-triangle-formation.patch
COPY patches/0002-add-optional-virtual-floor.patch /tmp/0002-add-optional-virtual-floor.patch
COPY patches/0003-add-optional-vertical-inflation.patch /tmp/0003-add-optional-vertical-inflation.patch
RUN cd /workspace \
    && patch --batch --forward -p1 < /tmp/0001-add-triangle-formation.patch \
    && patch --batch --forward -p1 < /tmp/0002-add-optional-virtual-floor.patch \
    && patch --batch --forward -p1 < /tmp/0003-add-optional-vertical-inflation.patch

COPY ros_adapter/ /workspace/src/swarmcv_swarm_formation_adapter/
# The Gate-C receiver contains no AirSim library/client. It only connects to a
# bind-mounted Unix domain socket and publishes ROS observations.
COPY airsim_shadow_bridge/ /opt/swarmcv/airsim_shadow_bridge/
RUN chmod +x /workspace/src/swarmcv_swarm_formation_adapter/scripts/*.py \
        /opt/swarmcv/airsim_shadow_bridge/*.py \
    && source /opt/ros/noetic/setup.bash \
    && catkin_make -j1

RUN printf '%s\n' 'source /opt/ros/noetic/setup.bash' 'source /workspace/devel/setup.bash' \
      >> /root/.bashrc

#!/usr/bin/python3
"""Project transport configuration and reproducible diagnostics; no ROS calls."""
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

REVISION = 'GO1_UDP_V1'


def snapshot(root):
    profile = root / 'tools/fastdds_udp.xml'
    return dict(
        revision=REVISION,
        environment={
            k: os.environ.get(k)
            for k in (
                'RMW_IMPLEMENTATION',
                'FASTRTPS_DEFAULT_PROFILES_FILE',
                'FASTDDS_DEFAULT_PROFILES_FILE',
                'RMW_FASTRTPS_USE_QOS_FROM_XML',
                'GO1_DDS_PROFILE',
                'ROS_DOMAIN_ID',
                'ROS_LOCALHOST_ONLY',
                'ROS_DISCOVERY_SERVER',
            )
        },
        profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
        socket_limits={
            k: (Path('/proc/sys/net/core') / k).read_text().strip()
            for k in ('rmem_max', 'wmem_max')
            if (Path('/proc/sys/net/core') / k).exists()
        },
    )


def validate(root):
    profile = (root / 'tools/fastdds_udp.xml').resolve()
    if os.environ.get('RMW_IMPLEMENTATION') != 'rmw_fastrtps_cpp':
        raise RuntimeError('Source tools/env.sh: expected rmw_fastrtps_cpp')
    for key in ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE'):
        if Path(os.environ.get(key, '')).resolve() != profile:
            raise RuntimeError('Source tools/env.sh: incorrect ' + key)
    if os.environ.get('RMW_FASTRTPS_USE_QOS_FROM_XML') != '0':
        raise RuntimeError('Unexpected XML message QoS override')
    ns = {'f': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
    xml = ET.parse(profile)
    participant = xml.find('f:participant', ns)
    descriptors = xml.findall('f:transport_descriptors/f:transport_descriptor', ns)
    if (
        participant is None
        or participant.get('is_default_profile') != 'true'
        or participant.findtext('f:rtps/f:useBuiltinTransports', namespaces=ns) != 'false'
        or participant.findtext('f:rtps/f:userTransports/f:transport_id', namespaces=ns)
        != 'go1_udp'
        or len(descriptors) != 1
        or descriptors[0].findtext('f:transport_id', namespaces=ns) != 'go1_udp'
        or descriptors[0].findtext('f:type', namespaces=ns) != 'UDPv4'
    ):
        raise RuntimeError('GO1 UDP transport profile differs from reviewed configuration')
    return snapshot(root)


if __name__ == '__main__':
    state = validate(Path(__file__).resolve().parents[1])
    text = json.dumps(state, indent=2)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + '\n')
    print('ROS_TRANSPORT ' + json.dumps(state), flush=True)

# 2026-12-11T01:59:12.186989800
import vitis

client = vitis.create_client()
client.set_workspace(path="hls_zc702")

comp = client.create_hls_component(name = "hls_component",cfg_file = ["hls_config.cfg"],template = "empty_hls_component")

comp = client.get_component(name="hls_component")
comp.run(operation="SYNTHESIS")

vitis.dispose()

vitis.dispose()


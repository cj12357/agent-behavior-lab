import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from src.model import llama_context, request, route
from src.runtime_manager import RuntimeManager, apply_request_preferences, runtime_lease


class RuntimeTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.profile = {"backend":"llama_cpp","model":"local","endpoint":"http://127.0.0.1:8080/v1",
                        "weight_id":"test-weight","sampling":{"top_k":64,"top_p":0.95}}
        self.defaults = {"context":8192,"generate":2048,"temperature":0.6,"thinking":True,"top_k":64,"top_p":0.95}
        self.runtime = RuntimeManager(self.path,self.profile,self.defaults,96)
        self.cfg = self.defaults | {"model_profiles":{"cuda-gemma4":self.profile},"token_margin":96,
                                    "default_model_profile":"cuda-gemma4"}

    def test_request_preferences_reach_next_request_without_applying_startup(self):
        startup = self.runtime.load()["current"] | {"total_context":32768,"slots":2}
        self.runtime.dispatch("save_startup",startup)
        self.assertEqual(apply_request_preferences(self.cfg,self.path),self.cfg)
        self.assertEqual(self.runtime.load()["pending"],startup)
        self.assertNotEqual(self.runtime.load()["current"],startup)
        settings = self.defaults | {"context":16384,"generate":4096,"temperature":0.73,
                                    "top_k":17,"top_p":0.81,"thinking":False}
        self.runtime.dispatch("save_request",settings)
        cfg = route(apply_request_preferences(self.cfg,self.path))
        payload = request(cfg,[])
        self.assertEqual(cfg["context"],16384)
        self.assertEqual(payload["max_tokens"],4096)
        self.assertEqual(payload["temperature"],0.73)
        self.assertEqual((payload["top_k"],payload["top_p"]),(17,0.81))
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.runtime.dispatch("reset_request")
        self.assertEqual(apply_request_preferences(self.cfg,self.path),self.cfg)
        self.assertEqual(self.runtime.load()["pending"],startup)

    @skipUnless(os.name == "nt", "Windows listener lookup")
    def test_listener_distinguishes_unbound_listener_from_occupied_port(self):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", 0))
            adapter = self.runtime.adapter
            adapter.port = probe.getsockname()[1]
            self.assertIsNone(adapter.listener())
            probe.listen()
            identity = adapter.listener()
            self.assertEqual(identity["ProcessId"], os.getpid())
            self.assertGreater(int(identity["Ticks"]), 0)
            with self.assertRaisesRegex(ValueError, "端口由其它进程占用"):
                adapter.adopt(identity)

    def test_cloud_edits_use_only_supported_fields_and_do_not_change_cuda(self):
        cloud_defaults = {"context":8192,"generate":2048,"temperature":0.6,"top_p":1}
        manager = RuntimeManager(self.path,self.profile,self.defaults,96,{"cloud":cloud_defaults})
        cloud = {"backend":"openai_compatible","model":"example","endpoint":"https://example.invalid/v1",
                 "thinking":False,"context_limit":8192}
        original = self.cfg | {"model_profiles":self.cfg["model_profiles"] | {"cloud":cloud}}
        with self.assertRaises(ValueError):
            manager.dispatch("save_request",cloud_defaults | {"top_k":8},"cloud")
        manager.dispatch("save_request",cloud_defaults | {"top_p":0.83},"cloud")
        config = apply_request_preferences(original,self.path)
        self.assertEqual(config["model_profiles"]["cuda-gemma4"],self.profile)
        payload = request(route(config | {"default_model_profile":"cloud"}),[])
        self.assertEqual(payload["top_p"],0.83)
        self.assertNotIn("top_k",payload)
        self.assertNotIn("enable_thinking",payload)

    def test_experiment_lease_blocks_all_edits_and_lifecycle_actions(self):
        with runtime_lease(self.path,exclusive=False), runtime_lease(self.path,exclusive=False):
            for action,settings in [("save_request",self.defaults),("save_startup",self.runtime.load()["current"]),
                                    ("reset_request",None),("start",None),("stop",None),("restart",None)]:
                with self.subTest(action=action), self.assertRaises(ValueError):
                    self.runtime.dispatch(action,settings)
        self.runtime.dispatch("save_request",self.defaults)

    def test_start_and_stop_preserve_committed_startup_configuration(self):
        adapter = self.runtime.adapter
        chosen = self.runtime.load()["current"] | {"slots":2,"total_context":16384,"cache_k":"q8_0","kv_offload":False}
        self.runtime.dispatch("save_startup",chosen)
        process = {"pid":47}
        with patch.object(adapter,"listener",return_value=None), patch.object(adapter,"check_files"), \
             patch.object(self.runtime,"_launch",return_value=process) as launch:
            self.runtime._operate_locked("start")
        args = launch.call_args.args[0]
        self.assertEqual(args[args.index("--cache-type-k")+1],"q8_0")
        self.assertIn("--no-kv-offload",args)
        self.assertEqual(self.runtime.load()["process"],process)
        self.assertEqual(self.runtime.load()["current"],chosen)
        listener = {"ProcessId":47}
        with patch.object(adapter,"listener",return_value=listener), patch.object(adapter,"adopt"), \
             patch.object(adapter,"health",return_value={"in_flight":0}), patch.object(adapter,"stop") as stop:
            self.runtime._operate_locked("stop")
        stop.assert_called_once_with(listener)
        self.assertIsNone(self.runtime.load()["process"])
        self.assertEqual(self.runtime.load()["current"],chosen)

    def test_successful_restart_commits_configuration_after_launch(self):
        adapter = self.runtime.adapter
        pending = self.runtime.load()["current"] | {"total_context":32768,"slots":2}
        self.runtime.dispatch("save_startup",pending)
        listener = {"ProcessId":46}
        with patch.object(adapter,"listener",return_value=listener), patch.object(adapter,"adopt"), \
             patch.object(adapter,"health",return_value={"in_flight":0}), patch.object(adapter,"check_files"), \
             patch.object(adapter,"stop") as stop, patch.object(self.runtime,"_launch",return_value={"pid":47}) as launch:
            self.runtime._operate_locked("restart")
        stop.assert_called_once_with(listener)
        self.assertEqual(launch.call_args.args[1],pending)
        self.assertEqual(self.runtime.load()["current"],pending)
        self.assertIsNone(self.runtime.load()["pending"])

    def test_failed_restart_keeps_pending_and_restores_exact_previous_args(self):
        adapter = self.runtime.adapter
        previous = self.runtime.load()["current"]
        pending = previous | {"total_context":32768,"slots":2}
        self.runtime.dispatch("save_startup",pending)
        args = ["trusted-exe","original","args"]
        listener = {"ProcessId":46}
        with patch.object(adapter,"listener",return_value=listener), patch.object(adapter,"adopt",return_value=args), \
             patch.object(adapter,"health",return_value={"in_flight":0}), patch.object(adapter,"check_files"), \
             patch.object(adapter,"stop") as stop, patch.object(self.runtime,"_launch",
                 side_effect=[RuntimeError("test startup failure"),{"pid":47}]) as launch:
            self.runtime._operate_locked("restart")
        stop.assert_called_once_with(listener)
        self.assertEqual(launch.call_args.args[:2],(args,None))
        state = self.runtime.load()
        self.assertEqual(state["current"],previous)
        self.assertEqual(state["pending"],pending)
        self.assertEqual(state["error"],"test startup failure")
        self.assertEqual(state["process"],{"pid":47})
        self.assertIsNotNone(state["rollback"])

    def test_stop_refuses_busy_slot(self):
        adapter = self.runtime.adapter
        with patch.object(adapter,"listener",return_value={"ProcessId":46}), patch.object(adapter,"adopt"), \
             patch.object(adapter,"health",return_value={"in_flight":1}), patch.object(adapter,"stop") as stop:
            self.runtime._operate_locked("stop")
        stop.assert_not_called()
        self.assertIsNotNone(self.runtime.load()["error"])

    def test_slot_context_does_not_treat_total_as_request_capacity(self):
        props = {"total_slots":2,"default_generation_settings":{"n_ctx":16384}}
        with patch("src.model.api",return_value=[{"n_ctx":8192},{"n_ctx":8192}]):
            self.assertEqual(llama_context(self.profile,props),8192)
        with patch("src.model.api",side_effect=OSError), self.assertRaises(ValueError):
            llama_context(self.profile,props)

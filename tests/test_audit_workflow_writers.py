from scripts.audit_workflow_writers import inventory


def test_inventory_tracks_paths_and_credentials_with_a_multiline_call(tmp_path):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "collect.yml").write_text(r"""
permissions:
  contents: read
jobs:
  capture:
    permissions:
      contents: write
    steps:
      - name: Save quotes
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        run: |
          # bash scripts/ci_push.sh ignore outputs/ignored
          bash scripts/ci_push.sh "collect $(date -u +%F)" \
            outputs/options_archive/ config/faf_exposure.yaml
""")
    report = inventory(tmp_path)
    assert report["writer_calls"] == report["writer_workflows"] == 1
    assert report["configuration_paths"] == ["config/faf_exposure.yaml"]
    assert report["writers"][0]["paths"] == ["outputs/options_archive/", "config/faf_exposure.yaml"]
    assert report["writers"][0]["contents_permission"] == "write"
    assert report["writers"][0]["credential"] == "github_actions_token"
    assert report["unresolved"] == []


def test_inventory_flags_unsupported_and_direct_writes(tmp_path):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "collect.yml").write_text("""
jobs:
  capture:
    steps:
      - run: |
          bash scripts/ci_push.sh "dynamic" "$TARGET"
          git push origin main
      - uses: stefanzweifel/git-auto-commit-action@v5
""")
    report = inventory(tmp_path)
    assert report["writer_calls"] == 0
    assert {row["reason"] for row in report["unresolved"]} == {
        "unparsed_ci_push_arguments", "direct_git_or_github_write", "third_party_write_action",
    }

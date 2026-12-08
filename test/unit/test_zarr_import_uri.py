#!/usr/bin/env python

#
# Copyright (C) 2026 University of Dundee & Open Microscopy Environment.
# All rights reserved.
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

import pytest
from omero.model import ImageI
from omero_zarr import zarr_import
from omero_zarr.zarr_import import (
    get_profile_endpoint,
    get_uri_name,
    resolve_uri,
    set_external_info,
)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # local path
        (
            {"uri": "/local/path.zarr"},
            ("/local/path.zarr", {}, "/local/path.zarr", ""),
        ),
        # http(s)
        (
            {"uri": "https://h/bucket/p.zarr"},
            ("https://h/bucket/p.zarr", {}, "https://h/bucket/p.zarr", ""),
        ),
        (
            {"uri": "http://h/bucket/p.zarr"},
            ("http://h/bucket/p.zarr", {}, "http://h/bucket/p.zarr", ""),
        ),
        (
            {"uri": "https://h/bucket/p.zarr", "parseuri": True},
            (
                "https://h/bucket/p.zarr",
                {},
                "s3://h/bucket/p.zarr",
                "anonymous=true",
            ),
        ),
        # s3
        (
            {
                "uri": "s3://bucket/p.zarr",
                "endpoint": "https://e.example.com",
                "profile": "P",
            },
            (
                "s3://bucket/p.zarr",
                {
                    "client_kwargs": {"endpoint_url": "https://e.example.com"},
                    "profile": "P",
                },
                "s3://e.example.com/bucket/p.zarr",
                "profile=P",
            ),
        ),
        # s3: endpoint without scheme gets https:// prepended
        (
            {
                "uri": "s3://bucket/p.zarr",
                "endpoint": "e.example.com",
                "profile": "P",
            },
            (
                "s3://bucket/p.zarr",
                {
                    "client_kwargs": {"endpoint_url": "https://e.example.com"},
                    "profile": "P",
                },
                "s3://e.example.com/bucket/p.zarr",
                "profile=P",
            ),
        ),
        # s3: https endpoint with port
        (
            {
                "uri": "s3://bucket/p.zarr",
                "endpoint": "https://e.example.com:9000",
                "nosignrequest": True,
            },
            (
                "s3://bucket/p.zarr",
                {
                    "client_kwargs": {"endpoint_url": "https://e.example.com:9000"},
                    "anon": True,
                },
                "s3://e.example.com:9000/bucket/p.zarr",
                "anonymous=true",
            ),
        ),
        # s3: local_profile overrides the read profile but not the lsid
        (
            {
                "uri": "s3://bucket/p.zarr",
                "endpoint": "https://e.example.com",
                "profile": "P",
                "local_profile": "L",
            },
            (
                "s3://bucket/p.zarr",
                {
                    "client_kwargs": {"endpoint_url": "https://e.example.com"},
                    "profile": "L",
                },
                "s3://e.example.com/bucket/p.zarr",
                "profile=P",
            ),
        ),
        # s3: trailing slash
        (
            {
                "uri": "s3://bucket/p.zarr/",
                "endpoint": "https://e.example.com",
                "nosignrequest": True,
            },
            (
                "s3://bucket/p.zarr/",
                {
                    "client_kwargs": {"endpoint_url": "https://e.example.com"},
                    "anon": True,
                },
                "s3://e.example.com/bucket/p.zarr/",
                "anonymous=true",
            ),
        ),
    ],
)
def test_resolve_uri(kwargs: dict, expected: tuple) -> None:
    uri = kwargs.pop("uri")
    assert resolve_uri(uri, **kwargs) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        # nosignrequest without endpoint
        {"uri": "s3://bucket/p.zarr", "nosignrequest": True},
        # s3 with both profile and nosignrequest
        {
            "uri": "s3://bucket/p.zarr",
            "endpoint": "https://e",
            "profile": "P",
            "nosignrequest": True,
        },
        # s3 with neither profile nor nosignrequest
        {"uri": "s3://bucket/p.zarr", "endpoint": "https://e"},
        # local_profile without profile
        {
            "uri": "s3://bucket/p.zarr",
            "endpoint": "https://e",
            "local_profile": "L",
            "nosignrequest": True,
        },
        # --parseuri with s3
        {
            "uri": "s3://bucket/p.zarr",
            "endpoint": "https://e",
            "nosignrequest": True,
            "parseuri": True,
        },
        # s3 URI with a query
        {
            "uri": "s3://bucket/p.zarr?x=1",
            "endpoint": "https://e",
            "nosignrequest": True,
        },
        # s3 URI with no key
        {
            "uri": "s3://bucket",
            "endpoint": "https://e",
            "nosignrequest": True,
        },
        # s3 endpoint with an invalid scheme
        {
            "uri": "s3://bucket/p.zarr",
            "endpoint": "ftp://e",
            "nosignrequest": True,
        },
        # s3 http endpoint (omero-zarr-pixel-buffer always uses https)
        {
            "uri": "s3://bucket/p.zarr",
            "endpoint": "http://localhost:9000",
            "nosignrequest": True,
        },
        # --endpoint with http
        {"uri": "https://h/p.zarr", "endpoint": "https://e"},
        # --profile with http
        {"uri": "https://h/p.zarr", "profile": "P"},
        # --nosignrequest with http
        {"uri": "https://h/p.zarr", "nosignrequest": True},
        # flags with a local path
        {"uri": "/local/p.zarr", "endpoint": "https://e"},
        {"uri": "/local/p.zarr", "nosignrequest": True},
        {"uri": "/local/p.zarr", "parseuri": True},
    ],
)
def test_resolve_uri_errors(kwargs: dict) -> None:
    uri = kwargs.pop("uri")
    with pytest.raises(ValueError):
        resolve_uri(uri, **kwargs)


def test_resolve_uri_endpoint_from_profile(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    calls = []

    def fake_get_profile_endpoint(profile: str) -> str:
        calls.append(profile)
        return "https://e.example.com"

    monkeypatch.setattr(zarr_import, "get_profile_endpoint", fake_get_profile_endpoint)
    open_uri, so, lsid_base, lsid_query = resolve_uri("s3://bucket/p.zarr", profile="P")
    assert calls == ["P"]
    assert open_uri == "s3://bucket/p.zarr"
    assert so == {
        "client_kwargs": {"endpoint_url": "https://e.example.com"},
        "profile": "P",
    }
    assert lsid_base == "s3://e.example.com/bucket/p.zarr"
    assert lsid_query == "profile=P"
    assert (
        "INFO: Using endpoint https://e.example.com from AWS profile 'P'"
        in capsys.readouterr().out
    )


def test_resolve_uri_endpoint_lookup_uses_local_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_get_profile_endpoint(profile: str) -> str:
        calls.append(profile)
        return "https://e.example.com"

    monkeypatch.setattr(zarr_import, "get_profile_endpoint", fake_get_profile_endpoint)
    resolve_uri("s3://bucket/p.zarr", profile="P", local_profile="L")
    assert calls == ["L"]


def test_resolve_uri_profile_without_endpoint_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(zarr_import, "get_profile_endpoint", lambda profile: None)
    with pytest.raises(ValueError, match="--endpoint is required"):
        resolve_uri("s3://bucket/p.zarr", profile="P")


def test_resolve_uri_explicit_endpoint_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(profile: str) -> None:
        raise AssertionError("get_profile_endpoint should not be called")

    monkeypatch.setattr(zarr_import, "get_profile_endpoint", fail)
    resolve_uri("s3://bucket/p.zarr", endpoint="https://e", profile="P")


def test_get_profile_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    credentials = tmp_path / "credentials"
    credentials.write_text(
        "[test-read]\n"
        "aws_access_key_id = X\n"
        "aws_secret_access_key = Y\n"
        "endpoint_url = https://e.example.com\n"
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    assert get_profile_endpoint("test-read") == "https://e.example.com"


def test_get_profile_endpoint_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "cred"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    with pytest.raises(ValueError, match="not found"):
        get_profile_endpoint("no-such-profile")


@pytest.mark.parametrize(
    "uri, expected",
    [
        ("https://h/a/Pos20.ome.zarr/0", "Pos20.ome.zarr/0"),
        ("https://h/a/x.zarr/", "x.zarr"),
        ("s3://bucket/a/x.zarr", "x.zarr"),
        ("/local/x.zarr", "x.zarr"),
    ],
)
def test_get_uri_name(uri: str, expected: str) -> None:
    assert get_uri_name(uri) == expected


@pytest.mark.parametrize(
    "kwargs, image_path, expected",
    [
        (
            {"uri": "https://h/p.zarr", "lsid_base": "https://h/p.zarr"},
            None,
            "https://h/p.zarr",
        ),
        (
            {
                "uri": "https://h/bucket/p.zarr",
                "lsid_base": "s3://h/bucket/p.zarr",
                "lsid_query": "anonymous=true",
            },
            "0",
            "s3://h/bucket/p.zarr/0?anonymous=true",
        ),
        (
            {
                "uri": "s3://bucket/p.zarr",
                "lsid_base": "s3://e/bucket/p.zarr/",
                "lsid_query": "profile=P",
            },
            "0",
            "s3://e/bucket/p.zarr/0?profile=P",
        ),
        (
            {"uri": "/local/p.zarr", "lsid_base": "/local/p.zarr"},
            "A/1/0",
            "/local/p.zarr/A/1/0",
        ),
    ],
)
def test_set_external_info(kwargs: dict, image_path: str, expected: str) -> None:
    image = ImageI()
    set_external_info(image, kwargs, image_path)
    assert image.details.externalInfo.lsid.val == expected

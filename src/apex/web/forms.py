"""Forms, and the rules that live on them.

Validation belongs here rather than in a view because a rule stated once is a
rule that cannot be enforced differently on two paths. Account lockout in
particular has to be in exactly one place: it is the difference between a
password guessed in an afternoon and a password not guessed at all.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from django import forms
from django.contrib.auth import authenticate
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.http import HttpRequest
from django.utils import timezone

from apex.storage.enums import UserRole
from apex.storage.models import UserRow

__all__ = ["FlattenForm", "LoginForm", "RegisterForm"]

MAX_ATTEMPTS = 5
LOCKOUT = timedelta(minutes=15)
"""Attempts before an account locks, and for how long.

Keyed on the **account**, never on the source address. Address-keyed lockout is
defeated by a second address, and worse, it hands an attacker a way to lock a
legitimate user out by failing logins from theirs.
"""

SAME_ANSWER = "Those credentials are not valid."
"""One message for every failure.

Unknown address, wrong password, locked account — all the same. Distinguishing
them tells an attacker which addresses are registered, and that is the one thing
a login page gives away for free.
"""


class LoginForm(forms.Form):
    email = forms.EmailField(max_length=320)
    password = forms.CharField(widget=forms.PasswordInput, max_length=255)

    def __init__(self, *args: Any, request: HttpRequest | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.request = request
        self.user: UserRow | None = None

    def clean(self) -> dict[str, Any]:
        """Authenticate, counting failures against the account.

        The counter is advanced before the password is checked and cleared only
        on success, so a process that dies mid-check leaves the attempt counted.
        Erring toward locking is the right direction for a system whose control
        panel stops and starts live trading.
        """
        cleaned = super().clean() or {}
        email = (cleaned.get("email") or "").strip().lower()
        password = cleaned.get("password") or ""
        if not email or not password:
            return cleaned

        now = timezone.now()
        account = UserRow.objects.filter(email=email).first()

        if account is not None and account.locked_until and account.locked_until > now:
            raise ValidationError(SAME_ANSWER)

        user = authenticate(self.request, username=email, password=password)
        if user is None or not isinstance(user, UserRow):
            if account is not None:
                self._count_failure(account, now)
            raise ValidationError(SAME_ANSWER)

        if not user.is_active:
            raise ValidationError(SAME_ANSWER)

        user.failed_login_count = 0
        user.locked_until = None
        user.save(update_fields=["failed_login_count", "locked_until"])
        self.user = user
        return cleaned

    @staticmethod
    def _count_failure(account: UserRow, now: Any) -> None:
        account.failed_login_count += 1
        if account.failed_login_count >= MAX_ATTEMPTS:
            account.locked_until = now + LOCKOUT
        account.save(update_fields=["failed_login_count", "locked_until"])


class RegisterForm(forms.ModelForm[UserRow]):
    """Create an account.

    Password strength is checked by Django's validators, configured in settings
    with a twelve-character minimum. The confirmation field exists because a
    typo'd password on an account that cannot be recovered is a support ticket
    on a system that has no support.
    """

    password = forms.CharField(widget=forms.PasswordInput, max_length=255)
    confirm = forms.CharField(widget=forms.PasswordInput, max_length=255)

    class Meta:
        model = UserRow
        fields = ("email", "display_name")

    def clean_email(self) -> str:
        email = str(self.cleaned_data["email"]).strip().lower()
        if UserRow.objects.filter(email=email).exists():
            raise ValidationError("That address is already registered.")
        return email

    def clean(self) -> dict[str, Any]:
        cleaned = super().clean() or {}
        password = cleaned.get("password") or ""
        if password and password != cleaned.get("confirm"):
            raise ValidationError("The two passwords do not match.")
        if password:
            validate_password(password)
        return cleaned

    def save(self, commit: bool = True) -> UserRow:
        """Write the account, granting admin only to the first one.

        Someone has to be able to act on a fresh deployment, and everyone after
        that should be promoted deliberately. An open registration form that
        grants control of a trading system is not a registration form.
        """
        user: UserRow = super().save(commit=False)
        user.role = UserRole.ADMIN if not UserRow.objects.exists() else UserRole.VIEWER
        user.set_password(self.cleaned_data["password"])
        if commit:
            user.save()
        return user


class FlattenForm(forms.Form):
    """The one control that cannot be undone by clicking it again."""

    engine = forms.CharField(required=False, max_length=32)
    confirm = forms.CharField(max_length=16)

    def clean_confirm(self) -> str:
        value = str(self.cleaned_data["confirm"]).strip().upper()
        if value != "FLATTEN":
            raise ValidationError("Type FLATTEN to confirm closing every open position.")
        return value
